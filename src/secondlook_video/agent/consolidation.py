"""Consolidation: three fixed phases at the end of every run, after exploration ends.

  tidy     close questions the timeline already settles (close_question only)
  events   group moments into events (add_event only)
  summary  write the final video summary (write_summary)

Each phase offers only the tool it needs and has its own operation limits. A failed phase
is retried once with the rejection reason; if it fails again it is traced as failed and
consolidation moves on. Consolidation has its own token budget, so a run that used its
whole exploration budget can still consolidate. It never raises for a failed phase: the
run is kept, and the outcomes say what is missing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..memory import views
from .context import RunContext
from .phases import PHASES, consolidation_phase_names
from .planner import PlannerClient, PlannerError
from .prompt_builder import build_consolidation_context
from .helpers import announce, decide_and_execute, write_trace_event


@dataclass
class ConsolidationPhaseOutcome:
    phase_name: str
    status: str                       # "ok", "nothing_to_do", "failed" or "skipped_budget"
    attempts: int
    failure_reason: str | None = None


def count_events(run_context: RunContext) -> int:
    with run_context.session_factory() as session:
        return len(views.read_events(session, run_context.run_id))


def consolidation_problem(run_context: RunContext, phase_name: str, events_before: int) -> str | None:
    """A call can succeed and still not do what the phase is for (a write_memory call with the
    wrong operation, say). Returns text the planner sees on the retry, or None if all is well."""
    if phase_name == "consolidate_events" and count_events(run_context) <= events_before:
        return "no event was written. Write the events with add_event operations."
    if phase_name == "consolidate_summary":
        with run_context.session_factory() as session:
            if not views.read_video_summary(session, run_context.run_id):
                return "no summary was written. Use one set_video_summary operation."
    return None


def run_consolidation_phase(run_context: RunContext, planner_client: PlannerClient,
                            phase_name: str) -> ConsolidationPhaseOutcome:
    """One consolidation phase: up to consolidation_max_attempts_per_phase tries. A retry tells
    the planner why the previous try was not accepted (nothing from it was written: write_memory
    is atomic). Only the tidy phase may answer in plain text ("nothing to close")."""
    settings = run_context.settings
    may_decline = not PHASES[phase_name].require_tool_call
    failure_for_planner = None        # shown to the planner on the retry
    last_failure = None               # kept for the trace
    attempts_used = 0

    for attempt in range(1, settings.consolidation_max_attempts_per_phase + 1):
        budget_problem = run_context.budgets.consolidation_exhausted_reason()
        if budget_problem is not None:
            reason = budget_problem if last_failure is None else f"{budget_problem}; last failure: {last_failure}"
            return ConsolidationPhaseOutcome(phase_name, "skipped_budget", attempts_used, reason)
        attempts_used = attempt
        events_before = count_events(run_context)
        extra_context = build_consolidation_context(
            run_context.video.duration, failure_for_planner)

        try:
            outcome = decide_and_execute(
                run_context, planner_client, phase_name, extra_context=extra_context,
                reasoning_effort=settings.consolidation_reasoning_effort,
                trace_fields={"consolidation_attempt": attempt})
        except PlannerError as planner_error:
            last_failure = f"the planner gave no valid call ({planner_error})"
            failure_for_planner = "you did not make a valid write_memory call."
            continue

        result = outcome.tool_result
        if result is None:                              # the planner answered in plain text
            if may_decline:
                return ConsolidationPhaseOutcome(phase_name, "nothing_to_do", attempt)
            last_failure = failure_for_planner = (
                "you answered in plain text, but this step needs a write_memory call.")
            continue
        if not result.succeeded:
            last_failure = failure_for_planner = (
                result.error_message or f"the call ended with status {result.status}.")
            continue

        problem = consolidation_problem(run_context, phase_name, events_before)
        if problem is not None:
            last_failure = failure_for_planner = problem
            continue
        return ConsolidationPhaseOutcome(phase_name, "ok", attempt)

    return ConsolidationPhaseOutcome(phase_name, "failed", attempts_used, last_failure)


def consolidation_status(outcomes: list[ConsolidationPhaseOutcome]) -> str:
    if not outcomes:
        return "skipped"
    good_statuses = {"ok", "nothing_to_do"}
    if all(outcome.status in good_statuses for outcome in outcomes):
        return "ok"
    if any(outcome.status in good_statuses for outcome in outcomes):
        return "partial"
    return "failed"


def consolidation_trace_fields(outcomes: list[ConsolidationPhaseOutcome]) -> dict:
    return {
        "consolidation_status": consolidation_status(outcomes),
        "failed_consolidation_phases": [
            outcome.phase_name for outcome in outcomes
            if outcome.status not in ("ok", "nothing_to_do")],
    }


def run_consolidation(run_context: RunContext, planner_client: PlannerClient,
                      phase_names: list[str] | None = None) -> list[ConsolidationPhaseOutcome]:
    """Runs after every run's exploration, however it ended, or on its own for a stored run.
    phase_names selects phases; they always run in their fixed order."""
    all_phase_names = consolidation_phase_names()
    unknown_phase_names = set(phase_names or []) - set(all_phase_names)
    if unknown_phase_names:
        raise ValueError(f"unknown consolidation phase(s): {sorted(unknown_phase_names)}")
    selected_phase_names = (all_phase_names if phase_names is None
                            else [name for name in all_phase_names if name in phase_names])
    with run_context.session_factory() as session:
        moment_count = len(views.read_timeline(session, run_context.run_id))
    if moment_count == 0:
        # e.g. segmentation failed and nothing was surveyed: the events phase would only fail twice
        write_trace_event(run_context, "consolidation_skipped", reason="memory has no moments")
        announce(run_context, "[consolidation] skipped: memory has no moments")
        return []
    run_context.budgets.start_consolidation()
    announce(run_context, "[consolidation] starting")
    outcomes = []
    for phase_name in selected_phase_names:
        outcome = run_consolidation_phase(run_context, planner_client, phase_name)
        outcomes.append(outcome)
        write_trace_event(run_context, "consolidation_phase", **asdict(outcome))
        announce(
            run_context, f"[consolidation] {phase_name}: {outcome.status}"
            + (f" ({outcome.failure_reason})" if outcome.failure_reason else ""))
    budgets = run_context.budgets
    write_trace_event(
        run_context, "consolidation_end", status=consolidation_status(outcomes),
        consolidation_tokens_used=budgets.planner_tokens_used - budgets.exploration_planner_tokens_used,
        budgets=asdict(budgets))
    return outcomes
