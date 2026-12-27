"""
The memory write layer: one Pydantic model per operation and the function that applies it.

Pydantic checks the rules that live on a single field when the model is built: confidence
in [0, 1], priority in [1, 5], non-empty text, allowed values for level/kind/relation/status.
Rules that need more than one row -- evidence exists and lies in range, a time range lies
inside the video, an edge's endpoints exist -- are checked in the `_check_*` functions
below, before anything is written.

`apply(session, run_id, step, operation)` is the single dispatch point, used by the
write_memory tool. It does NOT open or commit a transaction itself -- call it inside
`with sessions.begin() as session:`, so that several operations from one planner call are
written atomically, and a rejected operation leaves nothing behind.

Merging: a merge only sets `merged_into` and hides the losing row from the read views. It
does not move the loser's evidence, entity links or edges onto the survivor, and it does
not extend the survivor's time range. Merge is for undoing accidental duplicate writes,
not for recording real-world recurrence (that is a 'recurs' or 'same_entity' edge).

UpdateMomentCaption is kept in this layer but is not offered to the planner by the
write_memory tool (it overwrote correct captions in a consolidation run).
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..storage.models import (
    Edge,
    EdgeEvidence,
    Entity,
    Event,
    Frame,
    Moment,
    MomentEvidence,
    OpenQuestion,
    Run,
    Video,
    VideoProfile,
)

__all__ = [
    "WriteRejected", "FrameId", "SetProfile", "SetVideoSummary", "AddMoment",
    "UpdateMomentCaption", "MergeMoments", "AddEntity", "MergeEntities", "AddEvent",
    "MergeEvents", "AddEdge", "RaiseQuestion", "CloseQuestion", "apply",
]

# Evidence must have the frame ID format, so the planner cannot put free text there.
FrameId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}_\d{7}$")]

class WriteRejected(ValueError):
    """A write that fails a rule spanning more than one row (see _check_* below)."""

TIME_ROUNDING_TOLERANCE_SECONDS = 0.01   # the precision at which times are shown to the planner

# ============================================================================ write operations
# NOTE: the Literal values below must stay in sync with the allowed-value tuples in
# models.py (MOMENT_LEVELS, ENTITY_KINDS, NODE_TYPES, RELATIONS, QUESTION_STATUSES).
# A future improvement is generating these from the same tuples instead of repeating
# them; left as plain literals for now since Pydantic reads better this way.

class SetProfile(BaseModel):
    genre: str = Field(min_length=1)
    topics: list[str] = Field(default_factory=list)
    people_present: str | None = None
    style_notes: str | None = None
    confidence: float = Field(ge=0, le=1)


class SetVideoSummary(BaseModel):
    """Written once, by the consolidation layer, after the exploration has ended."""
    summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AddMoment(BaseModel):
    t_start: float = Field(ge=0)
    t_end: float
    caption: str = Field(min_length=1)
    level: Literal["coarse", "fine"]
    source_tool: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    evidence: list[FrameId] = Field(min_length=1)      # frame IDs
    entity_ids: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_order(self) -> "AddMoment":
        if self.t_end < self.t_start:
            raise ValueError("t_end must be >= t_start")
        return self


class UpdateMomentCaption(BaseModel):
    moment_id: int
    caption: str = Field(min_length=1)


class MergeMoments(BaseModel):
    losers: list[int] = Field(min_length=1)
    survivor: int

    @model_validator(mode="after")
    def _check_disjoint(self) -> "MergeMoments":
        if self.survivor in self.losers:
            raise ValueError("the survivor cannot also be a loser")
        return self


class AddEntity(BaseModel):
    kind: Literal["person", "animal", "object", "place"]
    label: str = Field(min_length=1)
    description: str | None = None
    moment_ids: list[int] = Field(min_length=1)    # an entity's evidence comes from these


class MergeEntities(BaseModel):
    losers: list[int] = Field(min_length=1)
    survivor: int

    @model_validator(mode="after")
    def _check_disjoint(self) -> "MergeEntities":
        if self.survivor in self.losers:
            raise ValueError("the survivor cannot also be a loser")
        return self


class AddEvent(BaseModel):
    title: str = Field(min_length=1, description="Short title: what happens in this event.")
    description: str | None = None
    confidence: float = Field(ge=0, le=1)
    moment_ids: list[int] = Field(
        min_length=1,
        description="Ids of the existing moments this event groups (the number after 'm' in the "
                    "timeline). The event's evidence comes from these moments; no frame IDs are needed.")


class MergeEvents(BaseModel):
    losers: list[int] = Field(min_length=1)
    survivor: int

    @model_validator(mode="after")
    def _check_disjoint(self) -> "MergeEvents":
        if self.survivor in self.losers:
            raise ValueError("the survivor cannot also be a loser")
        return self


class AddEdge(BaseModel):
    src_type: Literal["moment", "event", "entity"]
    src_id: int
    dst_type: Literal["moment", "event", "entity"]
    dst_id: int
    # 'after' is accepted for convenience and stored as 'before' with src/dst swapped,
    # so only one direction ever needs to be queried.
    relation: Literal["before", "after", "part_of", "same_entity", "recurs", "causes", "contrasts"]
    confidence: float = Field(ge=0, le=1)
    evidence: list[FrameId] = Field(min_length=1)


class RaiseQuestion(BaseModel):
    text: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    priority: int = Field(
        ge=1, le=5,
        description="How urgent it is to look into this question: 1 = least urgent, "
                    "5 = most urgent. Questions with a higher number are looked at first.")              # 5 = most urgent


class CloseQuestion(BaseModel):
    question_id: int
    status: Literal["answered", "dropped"]


# ============================================================================ cross-row checks
# Rules involving more than one row. Called by the writers below, before anything is added.

_NODE_MODELS = {"moment": Moment, "event": Event, "entity": Entity}


def _get_node(session: Session, run_id: str, node_type: str, node_id: int):
    """Fetch a moment/event/entity in this run, or raise. Used both to validate an ID
    and, where the caller needs it, to get the row itself (e.g. to attach a relationship)."""
    model = _NODE_MODELS.get(node_type)
    if model is None:
        raise WriteRejected(f"unknown node type {node_type!r}")
    row = session.get(model, node_id)
    if row is None or row.run_id != run_id:
        raise WriteRejected(f"{node_type} {node_id} does not exist in run {run_id!r}")
    return row


def _check_time_range(session: Session, run_id: str, t_start: float, t_end: float) -> None:
    run = session.get(Run, run_id)
    if run is None:
        raise WriteRejected(f"unknown run {run_id!r}")
    video = session.get(Video, run.video_id)
    if not (0 <= t_start <= t_end <= video.duration):
        raise WriteRejected(f"time range {t_start}-{t_end}s is outside the video (0-{video.duration}s)")


def _check_evidence_frames(session: Session, run_id: str, frame_ids: list[str],
                           t_start: float | None = None, t_end: float | None = None) -> None:
    if not frame_ids:
        raise WriteRejected("no evidence frames: every memory item needs at least one")
    run = session.get(Run, run_id)
    if run is None:
        raise WriteRejected(f"unknown run {run_id!r}")
    rows = session.execute(
        select(Frame.frame_id, Frame.t).where(
            Frame.video_id == run.video_id, Frame.frame_id.in_(frame_ids))
    ).all()
    found = {fid: t for fid, t in rows}
    missing = sorted(set(frame_ids) - found.keys())
    if missing:
        raise WriteRejected(f"frames not in this run's video: {missing}")
    if t_start is not None:
        outside = sorted(
            fid for fid, t in found.items()
            if not (t_start - TIME_ROUNDING_TOLERANCE_SECONDS <= t <= t_end + TIME_ROUNDING_TOLERANCE_SECONDS))
        if outside:
            raise WriteRejected(f"evidence frames outside {t_start}-{t_end}s: {outside}")


# ============================================================================ writers
# One function per operation. Each returns the row it wrote (or None for a merge/close).

def _write_set_profile(session: Session, run_id: str, step: int, op: SetProfile) -> VideoProfile:
    profile = session.get(VideoProfile, run_id)
    if profile is None:
        if session.get(Run, run_id) is None:
            raise WriteRejected(f"unknown run {run_id!r}")
        profile = VideoProfile(run_id=run_id, created_step=step)
        session.add(profile)
    profile.genre = op.genre
    profile.topics = op.topics
    profile.people_present = op.people_present
    profile.style_notes = op.style_notes
    profile.confidence = op.confidence
    profile.updated_step = step
    return profile

def _write_set_video_summary(session: Session, run_id: str, step: int,
                             op: SetVideoSummary) -> VideoProfile:
    profile = session.get(VideoProfile, run_id)
    if profile is None:
        raise WriteRejected(
            "the video has no profile yet; the summary can only be written after set_profile")
    profile.summary = op.summary
    profile.summary_step = step
    return profile


def _write_add_moment(session: Session, run_id: str, step: int, op: AddMoment) -> Moment:
    _check_time_range(session, run_id, op.t_start, op.t_end)
    _check_evidence_frames(session, run_id, op.evidence, op.t_start, op.t_end)
    entities = [_get_node(session, run_id, "entity", eid) for eid in op.entity_ids]
    moment = Moment(
        run_id=run_id, t_start=op.t_start, t_end=op.t_end, caption=op.caption,
        level=op.level, source_tool=op.source_tool, confidence=op.confidence,
        created_step=step, updated_step=step,
        evidence_links=[MomentEvidence(frame_id=f) for f in op.evidence],
        entities=entities,
    )
    session.add(moment)
    session.flush()  # assigns moment.moment_id
    return moment


def _write_update_caption(session: Session, run_id: str, step: int,
                          op: UpdateMomentCaption) -> Moment:
    moment = _get_node(session, run_id, "moment", op.moment_id)
    if moment.merged_into is not None:
        raise WriteRejected(f"moment {op.moment_id} was merged into m{moment.merged_into}; "
                            f"update that one instead")
    moment.caption = op.caption
    moment.version += 1
    moment.updated_step = step
    return moment


def _write_merge(session: Session, run_id: str, step: int, node_type: str,
                 losers: list[int], survivor: int) -> None:
    _get_node(session, run_id, node_type, survivor)
    for loser_id in losers:
        row = _get_node(session, run_id, node_type, loser_id)
        if row.merged_into is not None:
            raise WriteRejected(f"{node_type} {loser_id} is already merged into "
                                f"{node_type[0]}{row.merged_into}")
        row.merged_into = survivor
        row.updated_step = step


def _write_add_entity(session: Session, run_id: str, step: int, op: AddEntity) -> Entity:
    moments = [_get_node(session, run_id, "moment", mid) for mid in op.moment_ids]
    entity = Entity(
        run_id=run_id, kind=op.kind, label=op.label, description=op.description,
        created_step=step, updated_step=step, moments=moments,
    )
    session.add(entity)
    session.flush()  # assigns entity.entity_id
    return entity


def _write_add_event(session: Session, run_id: str, step: int, op: AddEvent) -> Event:
    moments = [_get_node(session, run_id, "moment", mid) for mid in op.moment_ids]
    event = Event(
        run_id=run_id, title=op.title, description=op.description, confidence=op.confidence,
        created_step=step, updated_step=step, moments=moments,
    )
    session.add(event)
    session.flush()  # assigns event.event_id
    return event


def _write_add_edge(session: Session, run_id: str, step: int, op: AddEdge) -> Edge:
    src_type, src_id, dst_type, dst_id, relation = (
        op.src_type, op.src_id, op.dst_type, op.dst_id, op.relation)
    if relation == "after":  # only 'before' is ever stored
        src_type, dst_type, src_id, dst_id, relation = dst_type, src_type, dst_id, src_id, "before"
    _get_node(session, run_id, src_type, src_id)
    _get_node(session, run_id, dst_type, dst_id)
    _check_evidence_frames(session, run_id, op.evidence)
    dup = session.execute(select(Edge.edge_id).where(
        Edge.run_id == run_id, Edge.src_type == src_type, Edge.src_id == src_id,
        Edge.dst_type == dst_type, Edge.dst_id == dst_id, Edge.relation == relation)).first()
    if dup:
        raise WriteRejected("this edge already exists")
    edge = Edge(
        run_id=run_id, src_type=src_type, src_id=src_id, dst_type=dst_type, dst_id=dst_id,
        relation=relation, confidence=op.confidence, created_step=step,
        evidence_links=[EdgeEvidence(frame_id=f) for f in op.evidence],
    )
    session.add(edge)
    session.flush()  # assigns edge.edge_id
    return edge


def _write_raise_question(session: Session, run_id: str, step: int,
                          op: RaiseQuestion) -> OpenQuestion:
    if session.get(Run, run_id) is None:
        raise WriteRejected(f"unknown run {run_id!r}")
    question = OpenQuestion(run_id=run_id, text=op.text, reason=op.reason,
                            priority=op.priority, raised_at_step=step)
    session.add(question)
    session.flush()  # assigns question.question_id
    return question


def _write_close_question(session: Session, run_id: str, step: int,
                          op: CloseQuestion) -> OpenQuestion:
    question = session.get(OpenQuestion, op.question_id)
    if question is None or question.run_id != run_id:
        raise WriteRejected(f"question {op.question_id} does not exist in run {run_id!r}")
    if question.status != "open":
        raise WriteRejected(f"question {op.question_id} is already {question.status}")
    question.status = op.status
    question.resolved_at_step = step
    return question


_WRITERS = {
    SetProfile: _write_set_profile,
    AddMoment: _write_add_moment,
    UpdateMomentCaption: _write_update_caption,
    MergeMoments: lambda s, r, st, op: _write_merge(s, r, st, "moment", op.losers, op.survivor),
    AddEntity: _write_add_entity,
    MergeEntities: lambda s, r, st, op: _write_merge(s, r, st, "entity", op.losers, op.survivor),
    AddEvent: _write_add_event,
    MergeEvents: lambda s, r, st, op: _write_merge(s, r, st, "event", op.losers, op.survivor),
    AddEdge: _write_add_edge,
    RaiseQuestion: _write_raise_question,
    CloseQuestion: _write_close_question,
    SetVideoSummary: _write_set_video_summary,
}


def apply(session: Session, run_id: str, step: int, op: BaseModel):
    """Validate and write one operation. Does not open or commit a transaction --
    call it inside `with sessions.begin() as session:` (several ops per call is fine
    and will be written atomically). Raises WriteRejected on a failed cross-row check."""
    writer = _WRITERS.get(type(op))
    if writer is None:
        raise WriteRejected(f"unknown write operation {type(op).__name__}")
    result = writer(session, run_id, step, op)
    session.flush()
    return result
