"""The critic: a checkpoint review every few Notice/Attend rounds.

The program computes a progress report (fine-moment coverage, uncovered stretches, recent
question activity, budget use); the critic reads it with the memory and answers with one
critic_review call: 'continue' or 'stop', a reason, and at most a few gap questions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..memory import views
from .context import RunContext
from .coverage import compute_fine_coverage
from .planner import PlannerClient, PlannerError
from .prompt_builder import build_critic_context
from .helpers import announce, decide_and_execute, write_trace_event


@dataclass(frozen=True)
class CriticOutcome:
    verdict: str                 # "continue" or "stop"
    reason: str
    gap_question_ids: list[int]


def run_critic(run_context: RunContext, planner_client: PlannerClient,
               rounds_done: int, window_start_step: int) -> CriticOutcome | None:
    """One critic review. Returns None when there is no usable verdict (the planner failed, or the call
    was rejected); the caller then carries on as if the critic had said 'continue', and the hard caps
    (budgets, max rounds) still apply.

    window_start_step is run_context.step_number at the start of the first round the review covers;
    questions raised or closed after that step count as 'recent'."""
    settings = run_context.settings
    duration_seconds = run_context.video.duration

    with run_context.session_factory() as session:
        moments = views.read_timeline(session, run_context.run_id)
        coverage = compute_fine_coverage(moments, duration_seconds, settings.critic_min_gap_seconds)
        open_question_count = len(views.read_open_questions(session, run_context.run_id))
        raised_count, closed_count = views.question_activity_since(
            session, run_context.run_id, window_start_step)

    extra_context = build_critic_context(
        duration_seconds=duration_seconds,
        covered_fraction=coverage.covered_fraction,
        uncovered_ranges=coverage.uncovered_ranges,
        rounds_done=rounds_done,
        recent_round_count=min(rounds_done, settings.critic_every_n_rounds),
        recent_raised_count=raised_count,
        recent_closed_count=closed_count,
        open_question_count=open_question_count,
        budget_lines=run_context.budgets.usage_lines(),
        max_gap_questions=settings.critic_max_gap_questions,
    )

    try:
        outcome = decide_and_execute(
            run_context, planner_client, "critic", extra_context=extra_context,
            reasoning_effort=settings.critic_reasoning_effort)
    except PlannerError:
        announce(run_context, "[checkpoint] critic: the planner gave no valid review; carrying on")
        return None

    result = outcome.tool_result
    if result is None or not result.succeeded:
        reason = result.error_message if result else "the planner declined"
        announce(run_context, f"[checkpoint] critic: no verdict ({reason}); carrying on")
        return None

    critic_outcome = CriticOutcome(
        verdict=result.data["verdict"], reason=result.data["reason"],
        gap_question_ids=result.data["gap_question_ids"])
    announce(run_context,
             f"[checkpoint] critic after round {rounds_done}: {critic_outcome.verdict} "
             f"(fine coverage {coverage.covered_fraction:.0%}, {len(critic_outcome.gap_question_ids)} "
             f"gap question(s)) -- {critic_outcome.reason}")
    # Not decision="stop": that key is written by log_stop, once, when the cycle actually ends.
    write_trace_event(
        run_context, "checkpoint", checkpoint_kind="critic", rounds_done=rounds_done,
        verdict=critic_outcome.verdict, reason=critic_outcome.reason,
        covered_fraction=round(coverage.covered_fraction, 4), uncovered_ranges=coverage.uncovered_ranges,
        gap_question_ids=critic_outcome.gap_question_ids, open_question_count=open_question_count,
        recent_raised_count=raised_count, recent_closed_count=closed_count,
        budgets=asdict(run_context.budgets))
    return critic_outcome
