"""Builds the system and user prompts the planner receives.

System prompt: the phase's system prompt plus its instruction (phases.py).
User prompt: the memory overview, the open questions, the full timeline and the events
(where the phase asks for them), the glance description (plan and segment), the current
plan, the last few steps, and a step-specific block ("This step") that the loop supplies.
No phase offers the read_memory tool, so everything the planner sees is built here.

This module only reads memory and RunContext's own fields. It never writes anything and
never calls the API.
"""
from __future__ import annotations

from ..memory import views
from ..timefmt import format_seconds
from .context import RunContext
from .phases import GLANCE_WINDOW_EXPLANATION, PHASES


def build_system_prompt(phase_name: str) -> str:
    phase = PHASES[phase_name]
    return f"{phase.system_prompt}\n\n{phase.instruction}"


def build_user_prompt(run_context: RunContext, phase_name: str,
                      extra_context: str | None = None) -> str:
    """Assembles the compact memory view, current plan, recent steps, and any
    phase-specific extra context (e.g. the segment to survey, the open
    question to attend to) into one user-turn string."""
    phase = PHASES[phase_name]
    sections: list[str] = []

    with run_context.session_factory() as session:
        overview = views.read_overview(session, run_context.run_id)
        duration_seconds = run_context.video.duration
        sections.append(
            f"## Memory overview\nVideo duration: {format_seconds(duration_seconds)}s "
            f"(no footage exists outside 0 to {format_seconds(duration_seconds)}s).\n"
            + views.render_overview(overview)
        )

        open_questions = views.read_open_questions(session, run_context.run_id)
        sections.append("## Open questions (p = priority; 5 = most urgent, 1 = least urgent)\n"
                        + views.render_open_questions(open_questions))

        if phase.include_timeline:
            moments = views.read_timeline(session, run_context.run_id)
            sections.append(
                f"## Timeline (all {len(moments)} moments, none left out)\n"
                + views.render_full_timeline(moments)
            )
        if phase.include_events:
            events = views.read_events(session, run_context.run_id)
            sections.append(f"## Events ({len(events)})\n" + views.render_events(events))

    if phase.include_glance_text and run_context.glance_text:
        glance_section = ("## Glance description\n" + GLANCE_WINDOW_EXPLANATION
                          + "\n\n" + run_context.glance_text)
        coverage_note = glance_coverage_note(run_context.glance_warnings)
        if coverage_note:
            glance_section += "\n\n" + coverage_note
        sections.append(glance_section)

    if run_context.current_plan:
        sections.append("## Current plan\n" + run_context.current_plan)

    if run_context.recent_step_summaries:
        recent = "\n".join(f"- {summary}" for summary in run_context.recent_step_summaries)
        sections.append("## Recent steps\n" + recent)

    if extra_context:
        sections.append(f"## This step\n{extra_context}")

    return "\n\n".join(sections)


# ============================================================================ extra context builder
def glance_coverage_note(glance_warnings: list[str]) -> str:
    """Explains to the planner what a glance warning means (a window cut off by the token
    limit or stuck in a repetition loop). Empty when there are no warnings."""
    if not glance_warnings:
        return ""
    return (
        "WARNING about the glance description: " + "; ".join(glance_warnings) + ".\n"
        "This means the named part of the description is missing or unreliable, so the "
        "topics and the scene count taken from it are a lower bound for the whole video. "
        "A repetition loop is a fault of the description generator, not evidence that the "
        "footage repeats. The survey will cover the whole video, so do not plan or raise "
        "questions just to probe the unreliable part."
    )


def build_glance_write_context(profile_text: str, glance_warnings: list[str]) -> str:
    extra_context = ("The glance tool returned this description.\n"
                     + GLANCE_WINDOW_EXPLANATION + "\n\n" + profile_text)
    coverage_note = glance_coverage_note(glance_warnings)
    if coverage_note:
        extra_context += (
            "\n\n" + coverage_note + "\nFill in topics only from what the description "
            "covers."
        )
    return extra_context


def build_segment_context(duration_seconds: float, segment_cap: int) -> str:
    return (
        f"Video duration: {format_seconds(duration_seconds)}s. "
        f"Maximum segments allowed: {segment_cap}. "
        "Do not choose the count from a target segment length. "
        "TBD: do not go below about 10 s per segment."   # TODO: determine this value with experiments
    )


def build_survey_context(segment_start: float, segment_end: float) -> str:
    return f"Survey this segment: {format_seconds(segment_start)}s to {format_seconds(segment_end)}s."


def build_notice_limit_context(max_new_questions: int) -> str:
    question_word = "question" if max_new_questions == 1 else "questions"
    return f"Limit for this round: raise at most {max_new_questions} open {question_word}."


def build_evidence_context(ask_data: dict) -> str:
    """The facts the planner needs to write a Moment, so it never has to infer
    a time from a frame ID: the examined range, the answer, and every frame ID
    with its time."""
    evidence_lines = "\n".join(
        f"- {frame_id} (t={format_seconds(timestamp)}s)"
        for frame_id, timestamp in zip(
            ask_data["evidence_frame_ids"], ask_data["evidence_timestamps"])
    )
    return (
        f"Range examined by ask_vlm: {format_seconds(ask_data['start_seconds'])}s to "
        f"{format_seconds(ask_data['end_seconds'])}s.\n\n"
        f"ask_vlm answer:\n{ask_data['answer']}\n\n"
        f"Evidence frames (cite the IDs exactly; t= is each frame's time in seconds):\n"
        f"{evidence_lines}"
    )


def build_survey_write_context(ask_data: dict) -> str:
    return (build_evidence_context(ask_data)
            + "\n\nWrite this as one coarse Moment for the examined range.")


def build_attend_context(question, duration_seconds: float) -> str:
    return (
        f"Open question #{question.question_id} (priority "
        f"{question.priority}): {question.text}\n"
        f"Reason it was raised: {question.reason}\n"
        f"The video is {format_seconds(duration_seconds)}s long; every time you give "
        f"ask_vlm must lie between 0 and {format_seconds(duration_seconds)}."
    )


def build_attend_write_context(question, ask_data: dict) -> str:
    return (
        f"Open question #{question.question_id}: {question.text}\n"
        f"Reason it was raised: {question.reason}\n\n"
        + build_evidence_context(ask_data)
        + f"\n\nUse question_id {question.question_id} in close_question."
    )


def build_critic_context(*, duration_seconds: float, covered_fraction: float,
                         uncovered_ranges: list[tuple[float, float]], rounds_done: int,
                         recent_round_count: int, recent_raised_count: int,
                         recent_closed_count: int, open_question_count: int,
                         budget_lines: list[str], max_gap_questions: int) -> str:
    """The 'This step' text for the critic. Every number in it is computed by the program,
    not by the model (see coverage.compute_fine_coverage and critic.run_critic)."""
    if uncovered_ranges:
        gap_lines = "\n".join(
            f"- {format_seconds(start)}s to {format_seconds(end)}s ({format_seconds(end - start)}s)"
            for start, end in uncovered_ranges)
    else:
        gap_lines = "- none"
    budget_text = "\n".join(f"- {line}" for line in budget_lines)
    return (
        f"Progress report (computed by the program; video length {format_seconds(duration_seconds)}s):\n"
        f"- Notice/Attend rounds done: {rounds_done}\n"
        f"- Share of the video covered by fine moments: {covered_fraction:.0%}\n"
        f"- In the last {recent_round_count} rounds: {recent_raised_count} questions raised, "
        f"{recent_closed_count} closed. Open now: {open_question_count}.\n"
        f"Stretches with no fine moment:\n{gap_lines}\n"
        f"Budget used:\n{budget_text}\n"
        f"Limit: add at most {max_gap_questions} gap question(s)."
    )


def build_consolidation_context(duration_seconds: float,
                                previous_failure: str | None = None) -> str:
    lines = [f"The exploration is finished. The video is {format_seconds(duration_seconds)}s long."]
    if previous_failure:
        lines.append(f"Your previous attempt at this step was not accepted: {previous_failure} "
                     "Nothing from it was written. Try again and fix this.")
    return "\n".join(lines)
