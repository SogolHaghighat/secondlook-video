"""
Read views of one run's memory.

Each view has a `read_*` function returning ORM objects and a `render_*` function turning
them into the short text a planner call sees. In the current agent, prompt_builder.py puts
these views into the prompts. The read_memory tool (tools/read_memory.py) exposes them as a
tool, kept for future agents; no phase offers it at the moment.
"""
from __future__ import annotations

from sqlalchemy import exists, func, select
from sqlalchemy.orm import Session, aliased

from ..storage.models import Entity, Event, Moment, OpenQuestion, VideoProfile
from ..timefmt import format_seconds

__all__ = [
    "read_events", "render_events","read_overview", "render_overview", "read_timeline", 
    "render_timeline", "read_video_summary", "read_entity", "render_entity", "read_open_questions", 
    "render_open_questions","coarse_moments_without_fine", "render_full_timeline", "question_activity_since",
    "approx_tokens", "format_moment_line",  "render_memory_snapshot"
]


# ============================================================================ token budgeting
def approx_tokens(text: str) -> int:
    """Rough estimate (~4 characters per token). A placeholder: not checked against the
    planner's own tokenizer. Used only by the paged timeline (render_timeline)."""
    return max(1, len(text) // 4)


# ============================================================================ overview
def read_overview(session: Session, run_id: str) -> dict:
    profile = session.get(VideoProfile, run_id)
    counts = {
        "moments": session.scalar(select(func.count()).select_from(Moment).where(
            Moment.run_id == run_id, Moment.merged_into.is_(None))),
        "events": session.scalar(select(func.count()).select_from(Event).where(
            Event.run_id == run_id, Event.merged_into.is_(None))),
        "entities": session.scalar(select(func.count()).select_from(Entity).where(
            Entity.run_id == run_id, Entity.merged_into.is_(None))),
        "open_questions": session.scalar(select(func.count()).select_from(OpenQuestion).where(
            OpenQuestion.run_id == run_id, OpenQuestion.status == "open")),
    }
    return {"profile": profile, "counts": counts}


def render_overview(view: dict) -> str:
    profile, counts = view["profile"], view["counts"]
    if profile is None:
        return "No video profile yet."
    lines = [f"Genre: {profile.genre} (confidence {profile.confidence:.2f})",
             f"Topics: {', '.join(profile.topics) or '-'}"]
    if profile.people_present:
        lines.append(f"People present: {profile.people_present}")
    if profile.style_notes:
        lines.append(f"Style: {profile.style_notes}")
    lines.append(f"Memory: {counts['moments']} moments, {counts['events']} events, "
                 f"{counts['entities']} entities, {counts['open_questions']} open questions")
    return "\n".join(lines)


# ============================================================================ timeline
def read_timeline(session: Session, run_id: str, level: str | None = None) -> list[Moment]:
    query = select(Moment).where(Moment.run_id == run_id, Moment.merged_into.is_(None))
    if level is not None:
        query = query.where(Moment.level == level)
    query = query.order_by(Moment.t_start, Moment.level)
    return list(session.scalars(query))


def format_moment_line(moment: Moment) -> str:
    entity_tags = "".join(f" [en{entity.entity_id}]" for entity in moment.entities)
    version = f" v{moment.version}" if moment.version > 1 else ""
    return (f"m{moment.moment_id} {format_seconds(moment.t_start)}-{format_seconds(moment.t_end)}s "
            f"{moment.level}{version} {moment.caption}{entity_tags}")


def render_timeline(moments: list[Moment], token_budget: int = 2000) -> list[str]:
    """One or more pages of timeline text, each within token_budget. Moments stay in
    time order across pages, so paging through them reads start to end. Used by the
    read_memory tool; the agent's prompts use render_full_timeline (no paging)."""
    if not moments:
        return ["(no moments yet)"]
    pages: list[str] = []
    page_lines: list[str] = []
    page_tokens = 0
    for moment in moments:
        line = format_moment_line(moment)
        line_tokens = approx_tokens(line)
        if page_lines and page_tokens + line_tokens > token_budget:
            pages.append("\n".join(page_lines))
            page_lines, page_tokens = [], 0
        page_lines.append(line)
        page_tokens += line_tokens
    if page_lines:
        pages.append("\n".join(page_lines))
    return pages


def render_full_timeline(moments: list[Moment]) -> str:
    """Every moment, in time order, on one page. No paging and no shortened captions:
    Notice must see everything the memory holds about the whole video."""
    if not moments:
        return "(no moments yet)"
    return "\n".join(format_moment_line(moment) for moment in moments)


def coarse_moments_without_fine(session: Session, run_id: str) -> list[Moment]: # critic support
    """Coarse moments with no fine moment overlapping their time range yet.
    Not used at the moment: the critic's coverage hint is time-based (agent/coverage.py).
    Kept as a possible coverage check for the critic or a hint for Notice."""
    fine_moment = aliased(Moment)
    query = (
        select(Moment)
        .where(Moment.run_id == run_id, Moment.level == "coarse", Moment.merged_into.is_(None))
        .where(~exists(
            select(fine_moment.moment_id).where(
                fine_moment.run_id == Moment.run_id, fine_moment.level == "fine",
                fine_moment.merged_into.is_(None),
                fine_moment.t_start < Moment.t_end, fine_moment.t_end > Moment.t_start)
        ))
        .order_by(Moment.t_start)
    )
    return list(session.scalars(query))


# ============================================================================ entities
def read_entity(session: Session, run_id: str, entity_id: int) -> Entity | None:
    entity = session.get(Entity, entity_id)
    if entity is None or entity.run_id != run_id:
        return None
    return entity


def render_entity(entity: Entity | None) -> str:
    if entity is None:
        return "(entity not found)"
    lines = [f"en{entity.entity_id} {entity.kind}: {entity.label}"]
    if entity.description:
        lines.append(entity.description)
    for moment in sorted(entity.moments, key=lambda moment: moment.t_start):
        lines.append(f"  m{moment.moment_id} {format_seconds(moment.t_start)}-"
                     f"{format_seconds(moment.t_end)}s {moment.caption}")
    return "\n".join(lines)


# ============================================================================ open questions
def read_open_questions(session: Session, run_id: str) -> list[OpenQuestion]:
    query = (select(OpenQuestion)
             .where(OpenQuestion.run_id == run_id, OpenQuestion.status == "open")
             .order_by(OpenQuestion.priority.desc(),
                       OpenQuestion.raised_at_step,
                       OpenQuestion.question_id))
    return list(session.scalars(query))


def render_open_questions(questions: list[OpenQuestion]) -> str:
    if not questions:
        return "(no open questions)"
    return "\n".join(f"q{question.question_id} (p{question.priority}) {question.text} — {question.reason}"
                     for question in questions)


def question_activity_since(session: Session, run_id: str, after_step: int) -> tuple[int, int]: # critic support
    """(questions raised, questions closed) with a step number greater than after_step."""
    raised_count = session.scalar(select(func.count()).select_from(OpenQuestion).where(
        OpenQuestion.run_id == run_id, OpenQuestion.raised_at_step > after_step))
    closed_count = session.scalar(select(func.count()).select_from(OpenQuestion).where(
        OpenQuestion.run_id == run_id, OpenQuestion.resolved_at_step > after_step))
    return raised_count, closed_count


# ============================================================================ summary and events
def read_video_summary(session: Session, run_id: str) -> str | None:
    profile = session.get(VideoProfile, run_id)
    return profile.summary if profile is not None else None


def read_events(session: Session, run_id: str) -> list[Event]:
    query = (select(Event).where(Event.run_id == run_id, Event.merged_into.is_(None))
             .order_by(Event.event_id))
    return list(session.scalars(query))


def render_events(events: list[Event]) -> str:
    """One line per event: its id, title, confidence and member moments with their time
    ranges (an event can have non-contiguous spans), then the description if there is one."""
    if not events:
        return "(no events yet)"
    lines = []
    for event in events:
        member_ranges = "; ".join(
            f"m{moment.moment_id} {format_seconds(moment.t_start)}-{format_seconds(moment.t_end)}s"
            for moment in sorted(event.moments, key=lambda moment: moment.t_start))
        description = f" -- {event.description}" if event.description else ""
        lines.append(f"ev{event.event_id} \"{event.title}\" (confidence {event.confidence:.2f}) "
                     f"[{member_ranges}]{description}")
    return "\n".join(lines)


# ============================================================================ whole memory, for the console
def render_memory_snapshot(session: Session, run_id: str) -> str:
    """Overview, timeline, events, summary and open questions of one run, as plain text."""
    sections = [
        ("overview", render_overview(read_overview(session, run_id))),
        ("timeline", render_full_timeline(read_timeline(session, run_id))),
        ("events", render_events(read_events(session, run_id))),
        ("summary", read_video_summary(session, run_id) or "(no summary)"),
        ("questions still open", render_open_questions(read_open_questions(session, run_id))),
    ]
    return "\n\n".join(f"--- Final memory: {title} ---\n{text}" for title, text in sections)
