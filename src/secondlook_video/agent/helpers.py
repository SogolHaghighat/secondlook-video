"""One planner step: build the prompts, ask the planner, execute its tool call through the
registry, and record everything in the budget and the trace.

Every tool call goes through registry.call_tool exactly once per planner decision, so the
trace stays a complete record of what actually ran.

Trace and phase helpers included here.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from ..tools import registry
from . import prompt_builder
from .context import RunContext, WriteLimits
from .phases import PHASES
from .planner import PlannerClient, PlannerError


@dataclass
class StepOutcome:
    """What one decide-and-execute cycle produced, for the caller to inspect."""
    tool_name: str | None          # None if the planner declined (require_tool_call=False)
    tool_result: registry.ToolResult | None


# ------------------------------------------------------------------ trace helpers
def write_trace_event(run_context: RunContext, record_type: str, **fields) -> None:
    """Trace records for things that do not go through registry.call_tool:
    planner decisions, the plan, stop reasons, run start and end."""
    if run_context.trace_logger is None:
        return
    run_context.trace_logger.write_record(
        record_type, run_id=run_context.run_id,
        step_number=run_context.step_number, **fields)


def announce(run_context: RunContext, message: str) -> None:
    """A console line that is not written to the trace."""
    if run_context.trace_logger:
        run_context.trace_logger.announce(message)


def prompt_trace_fields(run_context: RunContext, system_prompt: str,
                        user_prompt: str) -> dict:
    """The prompts one planner call received, as extra trace fields.
    Empty when trace_prompts is off."""
    if not run_context.settings.trace_prompts:
        return {}
    return {"system_prompt": system_prompt, "user_prompt": user_prompt}


def record_planner_decision(run_context: RunContext, phase_name: str,
                            decision, **trace_fields) -> None:
    """Budget plus trace for one planner call. Also starts the step this
    decision belongs to (a tool it chose runs inside the same step)."""
    run_context.budgets.planner_tokens_used += (
        decision.prompt_tokens + decision.completion_tokens)
    run_context.start_next_step()
    write_trace_event(
        run_context, "planner_decision", phase=phase_name,
        outcome="declined" if decision.declined else "tool_call",
        tool_name=decision.tool_name, retries_used=decision.retries_used,
        prompt_tokens=decision.prompt_tokens,
        completion_tokens=decision.completion_tokens,
        latency_seconds=round(decision.latency_seconds, 3),
        reasoning_effort=decision.reasoning_effort,
        response_text=decision.response_text,
        reasoning_text=decision.reasoning_text,
        **trace_fields)


def record_planner_failure(run_context: RunContext, phase_name: str,
                           planner_error: PlannerError, **trace_fields) -> None:
    run_context.budgets.planner_tokens_used += (
        planner_error.prompt_tokens + planner_error.completion_tokens)
    run_context.start_next_step()
    write_trace_event(
        run_context, "planner_decision", phase=phase_name, outcome="error",
        error_message=str(planner_error),
        last_validation_error=planner_error.last_error_message,
        prompt_tokens=planner_error.prompt_tokens,
        completion_tokens=planner_error.completion_tokens,
        reasoning_text=planner_error.reasoning_text,
        rejected_attempts=planner_error.rejected_attempts,
        **trace_fields)


def log_stop(run_context: RunContext, reason: str) -> None:
    run_context.record_step_summary(f"[checkpoint] stopping: {reason}")
    write_trace_event(run_context, "checkpoint", decision="stop", reason=reason,
                      budgets=asdict(run_context.budgets))


# ------------------------------------------------------------------ the step helpers
def decide_and_execute(run_context: RunContext, planner_client: PlannerClient,
                       phase_name: str, extra_context: str | None = None,
                       reasoning_effort: str | None = None,
                       trace_fields: dict | None = None,
                       moment_range: tuple[float, float] | None = None) -> StepOutcome:
    """The one pattern every tool-calling phase follows:
    build prompts -> ask the planner -> execute via the registry -> record a
    short summary for future prompts' "recent steps" section.

    moment_range, when given, is forced onto a single add_moment in the write (the
    range that was examined). Raises PlannerError upward if the planner never produces
    a valid call within its retry budget (only possible when the phase forces a call).
    """
    phase = PHASES[phase_name]
    trace_fields = trace_fields or {}
    system_prompt = prompt_builder.build_system_prompt(phase_name)
    user_prompt = prompt_builder.build_user_prompt(run_context, phase_name, extra_context)
    prompt_fields = prompt_trace_fields(run_context, system_prompt, user_prompt)
    announce(run_context, f"         ... asking the planner ({phase_name})")

    try:
        decision = planner_client.decide_tool_call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tool_names=phase.tool_names, require_tool_call=phase.require_tool_call,
            reasoning_effort=reasoning_effort,
        )
    except PlannerError as planner_error:
        record_planner_failure(run_context, phase_name, planner_error, **trace_fields, **prompt_fields)
        raise
    record_planner_decision(run_context, phase_name, decision, **trace_fields, **prompt_fields)

    if decision.declined:
        run_context.record_step_summary(f"[{phase_name}] planner declined to act")
        return StepOutcome(tool_name=None, tool_result=None)

    run_context.moment_range = moment_range
    run_context.write_limits = (
        WriteLimits(phase.allowed_ops, phase.max_operations)
        if phase.allowed_ops is not None or phase.max_operations is not None else None)
    try:
        result = registry.call_tool(run_context, decision.tool_name, decision.raw_arguments)
    finally:
        run_context.write_limits = None
        run_context.moment_range = None
    run_context.record_step_summary(
        f"[{phase_name}] {decision.tool_name} -> {result.status}"
        + (f": {result.error_message}" if result.error_message else ""))
    return StepOutcome(tool_name=decision.tool_name, tool_result=result)


# ------------------------------------------------------------------ different phase helpers
def survey_segment_cap(run_context: RunContext) -> int:
    """Most segments the survey may use: a share of the VLM calls still unused,
    so Attend keeps enough calls for its revisits."""
    budgets = run_context.budgets
    remaining_vlm_calls = budgets.max_vlm_calls - budgets.vlm_calls_used
    return max(1, int(remaining_vlm_calls * run_context.settings.survey_budget_share))


def fallback_segment_arguments(run_context: RunContext, segment_cap: int) -> dict:
    """Used when the planner cannot give a usable segmentation: fixed-length
    segments of about segment_fallback_seconds, never more than the cap."""
    segment_seconds = run_context.settings.segment_fallback_seconds
    segment_count = math.ceil(run_context.video.duration / segment_seconds)
    return {
        "strategy": "fixed_length",
        "target_segment_count": max(1, min(segment_count, segment_cap)),
        "scenes_counted": 0,   # the fallback does not count scenes
        "reason": "fallback: the planner's segmentation failed or was refused; "
                  "using a length-based default",
    }


def merge_adjacent_segments(segments: list[dict], max_count: int) -> list[dict]:
    """Group neighbouring segments into at most max_count groups. Groups are
    equal in number of segments, not in duration, which is good enough as a
    guard. Segments are contiguous, so the groups still tile the range."""
    if len(segments) <= max_count:
        return segments
    merged_segments = []
    for group_index in range(max_count):
        first_index = group_index * len(segments) // max_count
        last_index = (group_index + 1) * len(segments) // max_count - 1
        merged_segments.append({
            "start_seconds": segments[first_index]["start_seconds"],
            "end_seconds": segments[last_index]["end_seconds"],
        })
    return merged_segments


def notice_question_limit(round_number: int, settings) -> int:
    if round_number == 0:
        return settings.notice_max_new_questions_first
    return settings.notice_max_new_questions_later



