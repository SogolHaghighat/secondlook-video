"""The phase-scaffolded agent loop.

run_agent_loop(run_context, planner_client)
  1. Glance        code calls `glance` (one VLM call per time window); the planner writes
                   the video profile (glance_write)
  2. Plan          free text, stored on run_context.current_plan
  3. Segment       the planner chooses strategy and count; code caps the count by the VLM
                   budget and falls back to fixed-length segments if the planner fails
  4. Survey        per segment: ask_vlm (survey), then one coarse moment (survey_write)
  5. Notice/Attend repeated until a stop:
       Notice      the planner may raise prioritised open questions (or decline)
       Attend      code takes the top open question; the planner asks a sharper question
                   on a narrow range (attend) and writes a fine moment and closes the
                   question (attend_write)
       Critic      every N rounds, and once before a natural stop: continue or stop, plus
                   at most a few gap questions
  6. Consolidation tidy, events, summary (consolidation.py)

The code fixes the phase order, the tools offered per phase and whether a call is forced;
the planner's judgment works inside each phase.
"""
from __future__ import annotations

from dataclasses import asdict

from ..memory import views
from ..tools import registry
from . import prompt_builder
from .consolidation import consolidation_trace_fields, run_consolidation
from .context import RunContext
from .critic import run_critic
from .planner import PlannerClient, PlannerError
from .helpers import (
    decide_and_execute,
    log_stop,
    prompt_trace_fields,
    record_planner_decision,
    record_planner_failure,
    write_trace_event,
    survey_segment_cap,
    fallback_segment_arguments,
    merge_adjacent_segments,
    notice_question_limit,
)


# ------------------------------------------------------------------ phases
def run_glance(run_context: RunContext, planner_client: PlannerClient) -> bool:
    """Code calls glance (no planner choice involved), then the planner turns the
    free-text description into a set_profile write. Returns False if glance itself
    failed, so the caller can stop early."""
    run_context.start_next_step()
    glance_result = registry.call_tool(run_context, "glance", {})  # default frames per window
    run_context.record_step_summary(f"[glance] glance -> {glance_result.status}")
    if not glance_result.succeeded:
        return False

    run_context.glance_text = glance_result.data["profile_text"]
    run_context.glance_warnings = glance_result.warnings
    decide_and_execute(
        run_context, planner_client, "glance_write",
        extra_context=prompt_builder.build_glance_write_context(
            glance_result.data["profile_text"], glance_result.warnings))
    return True


def run_plan(run_context: RunContext, planner_client: PlannerClient) -> None:
    system_prompt = prompt_builder.build_system_prompt("plan")
    user_prompt = prompt_builder.build_user_prompt(run_context, "plan")
    prompt_fields = prompt_trace_fields(run_context, system_prompt, user_prompt)
    plan_text = planner_client.write_plan(system_prompt, user_prompt)
    run_context.budgets.planner_tokens_used += plan_text.prompt_tokens + plan_text.completion_tokens
    run_context.start_next_step()
    run_context.current_plan = plan_text.text
    run_context.record_step_summary(f"[plan] {plan_text.text[:100]}")
    write_trace_event(
        run_context, "plan_step", plan_text=plan_text.text,
        prompt_tokens=plan_text.prompt_tokens, completion_tokens=plan_text.completion_tokens,
        latency_seconds=round(plan_text.latency_seconds, 3),
        reasoning_effort=plan_text.reasoning_effort,
        reasoning_text=plan_text.reasoning_text,
        **prompt_fields,
    )


def run_segmentation(run_context: RunContext, planner_client: PlannerClient) -> list[dict]:
    """The planner chooses strategy and count; code enforces the budget cap and
    falls back to a length-based default if the planner fails. Returns the
    segments to survey (empty if segmentation failed entirely)."""
    segment_cap = survey_segment_cap(run_context)
    choice_source = "planner"
    system_prompt = prompt_builder.build_system_prompt("segment")
    user_prompt = prompt_builder.build_user_prompt(
        run_context, "segment",
        extra_context=prompt_builder.build_segment_context(run_context.video.duration, segment_cap),
    )
    prompt_fields = prompt_trace_fields(run_context, system_prompt, user_prompt)

    try:
        decision = planner_client.decide_tool_call(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tool_names=["segment"], require_tool_call=True,
        )
        segment_arguments = decision.raw_arguments
        record_planner_decision(run_context, "segment", decision, **prompt_fields)
    except PlannerError as planner_error:
        record_planner_failure(run_context, "segment", planner_error, **prompt_fields)
        choice_source = "fallback"
        run_context.start_next_step()
        segment_arguments = fallback_segment_arguments(run_context, segment_cap)

    segment_result = registry.call_tool(run_context, "segment", segment_arguments)

    if not segment_result.succeeded and choice_source == "planner":
        # well-formed call, but the tool refused it: use the fallback once
        choice_source = "fallback"
        segment_arguments = fallback_segment_arguments(run_context, segment_cap)
        run_context.start_next_step()
        segment_result = registry.call_tool(run_context, "segment", segment_arguments)

    if not segment_result.succeeded:
        run_context.record_step_summary("[segment] failed, nothing to survey")
        return []

    segments_before_merge = segment_result.data["segments"]
    segments = merge_adjacent_segments(segments_before_merge, segment_cap)
    if choice_source == "planner" and len(segments) < len(segments_before_merge):
        choice_source = "planner_merged_to_cap"

    run_context.record_step_summary(f"[segment] {len(segments)} segments ({choice_source})")
    write_trace_event(
        run_context, "segmentation_choice", source=choice_source,
        arguments_used=segment_arguments, segment_cap=segment_cap,
        segments_before_merge=len(segments_before_merge),
        segments_after_merge=len(segments),
    )
    return segments


def run_survey(run_context: RunContext, planner_client: PlannerClient,
               segments: list[dict]) -> None:
    """One question per segment, then a coarse Moment written from the answer.
    A failure in one segment (planner error or tool failure) skips that segment
    and never ends the run. Every failure is already in the trace."""
    for segment in segments:
        segment_start = segment["start_seconds"]
        segment_end = segment["end_seconds"]
        segment_trace_fields = {"segment_start": segment_start, "segment_end": segment_end}

        try:
            ask_outcome = decide_and_execute(
                run_context, planner_client, "survey",
                extra_context=prompt_builder.build_survey_context(segment_start, segment_end),
                trace_fields=segment_trace_fields,
            )
            if not (ask_outcome.tool_result and ask_outcome.tool_result.succeeded):
                continue   # ask_vlm failed; the tool_step record has the reason; skipping this segment

            ask_data = ask_outcome.tool_result.data
            decide_and_execute(
                run_context, planner_client, "survey_write",
                extra_context=prompt_builder.build_survey_write_context(ask_data),
                trace_fields=segment_trace_fields,
                moment_range=(ask_data["start_seconds"], ask_data["end_seconds"]),
            )
        except PlannerError:
            continue   # recorded as a planner_decision with outcome="error"; next segment


def run_notice(run_context: RunContext, planner_client: PlannerClient,
               max_new_questions: int) -> bool:
    """Returns True if the planner raised at least one question this round."""
    outcome = decide_and_execute(
        run_context, planner_client, "notice",
        extra_context=prompt_builder.build_notice_limit_context(max_new_questions))
    return bool(outcome.tool_result and outcome.tool_result.succeeded)


def run_attend(run_context: RunContext, planner_client: PlannerClient) -> bool:
    """Takes the top open question (a code decision, not the planner's), asks about it,
    writes the result back and closes the question. Returns False if there was nothing
    to attend to."""
    with run_context.session_factory() as session:
        open_questions = views.read_open_questions(session, run_context.run_id)
    if not open_questions:
        return False
    top_question = open_questions[0]  # already priority-sorted by the read view
    question_trace_fields = {"attended_question_id": top_question.question_id}

    ask_outcome = decide_and_execute(
        run_context, planner_client, "attend",
        extra_context=prompt_builder.build_attend_context(top_question, run_context.video.duration),
        trace_fields=question_trace_fields,
    )
    if not (ask_outcome.tool_result and ask_outcome.tool_result.succeeded):
        return True  # a question existed and was attempted; the loop continues

    ask_data = ask_outcome.tool_result.data
    decide_and_execute(
        run_context, planner_client, "attend_write",
        extra_context=prompt_builder.build_attend_write_context(top_question, ask_data),
        trace_fields=question_trace_fields,
        moment_range=(ask_data["start_seconds"], ask_data["end_seconds"]),
    )
    return True


def run_notice_attend_cycle(run_context: RunContext, planner_client: PlannerClient) -> None:
    settings = run_context.settings
    critic_enabled = settings.critic_every_n_rounds > 0
    round_start_steps: list[int] = []     # step_number at the start of each round, for the critic's window
    natural_stop_review_used = False
    skip_notice_this_round = False

    for round_number in range(settings.max_notice_attend_rounds):
        budget_problem = run_context.budgets.exhausted_reason()
        if budget_problem is not None:
            log_stop(run_context, f"Stopping due to budget exhaustion: {budget_problem}")
            return

        round_start_steps.append(run_context.step_number)
        if skip_notice_this_round:
            skip_notice_this_round = False
            raised_something = False
            write_trace_event(run_context, "notice_skipped", reason="attend_after_critic")
        else:
            raised_something = run_notice(
                run_context, planner_client, notice_question_limit(round_number, settings))
        attended_something = run_attend(run_context, planner_client)

        rounds_done = round_number + 1
        nothing_to_do = not raised_something and not attended_something
        is_last_round = rounds_done == settings.max_notice_attend_rounds

        # A review happens every N rounds, and once when the agent runs out of things to do (before
        # that stop is accepted). Never on the last round: the round cap ends the loop anyway.
        if nothing_to_do:
            review_due = critic_enabled and not is_last_round and not natural_stop_review_used
            natural_stop_review_used = natural_stop_review_used or review_due
        else:
            review_due = (critic_enabled and not is_last_round
                          and rounds_done % settings.critic_every_n_rounds == 0)

        critic_outcome = None
        if review_due:
            window_start_step = round_start_steps[max(0, rounds_done - settings.critic_every_n_rounds)]
            critic_outcome = run_critic(run_context, planner_client, rounds_done, window_start_step)
            if critic_outcome is not None and critic_outcome.verdict == "stop":
                log_stop(run_context, f"the critic said stop after round {rounds_done}: {critic_outcome.reason}")
                return

        if (settings.attend_after_critic and critic_outcome is not None
                and critic_outcome.verdict == "continue" and critic_outcome.gap_question_ids):
            skip_notice_this_round = True

        if nothing_to_do and not (critic_outcome and critic_outcome.gap_question_ids):
            log_stop(run_context, "nothing new to notice, no open questions")
            return

    log_stop(run_context, f"reached the maximum of {settings.max_notice_attend_rounds} Notice/Attend rounds")


def run_agent_loop(run_context: RunContext, planner_client: PlannerClient,
                   consolidate: bool = True) -> str:
    """Runs glance -> plan -> segment -> survey -> (notice/attend)* -> consolidation.
    Returns "finished", "failed" or "budget_exhausted"; this describes the exploration.
    How consolidation went is in the run_end record (consolidation_status), so a run can be
    "finished" with a partial consolidation. An unexpected exception is not caught: it is
    recorded in the trace as "crashed" and re-raised."""
    write_trace_event(run_context, "run_start", video_id=run_context.video.video_id,
                      duration_seconds=run_context.video.duration,
                      settings=run_context.versions)
    final_status = "crashed"     # only stays this way if an unexpected exception escapes
    error_message = None
    consolidation_fields = {"consolidation_status": "not_run", "failed_consolidation_phases": []}
    try:
        if not run_glance(run_context, planner_client):
            final_status = "failed"
            error_message = "glance failed"
        else:
            run_plan(run_context, planner_client)
            segments = run_segmentation(run_context, planner_client)
            run_survey(run_context, planner_client, segments)
            run_notice_attend_cycle(run_context, planner_client)
            # Decided before consolidation: its tokens also add to planner_tokens_used, which
            # would then look like an exhausted exploration budget.
            exploration_status = ("budget_exhausted"
                                  if run_context.budgets.exhausted_reason() is not None
                                  else "finished")
            if consolidate:
                consolidation_outcomes = run_consolidation(run_context, planner_client)
                consolidation_fields = consolidation_trace_fields(consolidation_outcomes)
            final_status = exploration_status    # set last, so a crash above stays "crashed"
    except PlannerError as planner_error:
        final_status = "failed"
        error_message = str(planner_error)
    except Exception as unexpected_error:
        error_message = f"{type(unexpected_error).__name__}: {unexpected_error}"
        raise
    finally:
        write_trace_event(run_context, "run_end", status=final_status,
                          error_message=error_message,
                          budgets=asdict(run_context.budgets), **consolidation_fields)
    return final_status
