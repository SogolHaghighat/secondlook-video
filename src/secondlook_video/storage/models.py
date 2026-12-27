"""
Every table in <data_root>/secondlook.db, defined once with SQLAlchemy 2.0.

The frame index (videos, frames) and the memory (everything else) share one file, so
evidence frame IDs are checked by foreign keys.

The database checks rules about a single row (NOT NULL, allowed values, ranges).
Rules that span several rows are checked in the write layer before anything is added, 
for example: a moment needs at least one evidence frame, evidence
lies inside the moment's time range, times lie inside the video, edge endpoints exist
in the same run.
"""
from __future__ import annotations

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Predictable names for constraints, so error messages say which rule failed.
NAMING = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING)


# Allowed values, kept here so the Pydantic tool models can reuse them.
RUN_KINDS = ("agent", "scripted", "baseline")
RUN_STATUSES = ("running", "finished", "failed", "budget_exhausted")
MOMENT_LEVELS = ("coarse", "fine")
ENTITY_KINDS = ("person", "animal", "object", "place")
NODE_TYPES = ("moment", "event", "entity")
RELATIONS = ("before", "part_of", "same_entity", "recurs",  # Layer 1
             "causes", "contrasts")                         # Layer 2
QUESTION_STATUSES = ("open", "answered", "dropped")


def one_of(column: str, values: tuple[str, ...]) -> CheckConstraint:
    listed = ", ".join(f"'{v}'" for v in values)
    return CheckConstraint(f"{column} IN ({listed})", name=f"{column}_values")


def unit_interval(column: str) -> CheckConstraint:
    return CheckConstraint(f"{column} BETWEEN 0 AND 1", name=f"{column}_range")


class Stepped:
    """Step IDs on every memory row, so the viewer can show what changed at each step."""
    created_step: Mapped[int] = mapped_column()
    updated_step: Mapped[int] = mapped_column()


# ============================================================================ frame index

class Video(Base):
    __tablename__ = "videos"

    video_id: Mapped[str] = mapped_column(primary_key=True)     # SHA-256 of the CFR file
    source_sha256: Mapped[str] = mapped_column(unique=True)     # SHA-256 as downloaded
    source_path: Mapped[str]
    cfr_path: Mapped[str]                                       # relative to data_root
    fps: Mapped[float]
    total_frames: Mapped[int]
    duration: Mapped[float]
    width: Mapped[int]
    height: Mapped[int]
    base_rate: Mapped[float]
    frame_format: Mapped[str]
    ingest_meta: Mapped[str]                                    # JSON text: settings, tool versions
    created_at: Mapped[str]
    title: Mapped[str | None]
    source_url: Mapped[str | None]
    license: Mapped[str | None]

    def __repr__(self) -> str:
        return f"Video({self.video_id[:16]}, {self.duration:.1f}s, {self.title!r})"


class Frame(Base):
    __tablename__ = "frames"
    __table_args__ = (
        UniqueConstraint("video_id", "frame_number"),
        Index("frames_video_t", "video_id", "t"),
    )

    frame_id: Mapped[str] = mapped_column(primary_key=True)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id"))
    frame_number: Mapped[int]                                   # frame number in the CFR file
    t: Mapped[float]                                            # frame_number / fps, seconds
    path: Mapped[str]                                           # relative to data_root
    width: Mapped[int]
    height: Mapped[int]

    def __repr__(self) -> str:
        return f"Frame({self.frame_id}, t={self.t:.2f})"


# ============================================================================ runs
class Run(Base):
    """One run of any system on one video: agent, bake-off, scripted, or the baseline."""
    __tablename__ = "runs"
    __table_args__ = (one_of("kind", RUN_KINDS), one_of("status", RUN_STATUSES))

    run_id: Mapped[str] = mapped_column(primary_key=True)       # e.g. 'run_20260925_glm_001'
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.video_id"))
    kind: Mapped[str]
    planner_model: Mapped[str | None]                           # None for scripted and baseline
    config: Mapped[dict] = mapped_column(JSON)                  # budgets, model revisions, dtype
    started_at: Mapped[str]                                     # ISO 8601, UTC
    finished_at: Mapped[str | None]
    status: Mapped[str] = mapped_column(default="running")


# ============================================================================ memory
class VideoProfile(Stepped, Base):
    __tablename__ = "video_profiles"
    __table_args__ = (unit_interval("confidence"),)

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), primary_key=True)
    genre: Mapped[str]
    topics: Mapped[list[str]] = mapped_column(JSON, default=list)
    people_present: Mapped[str | None]
    style_notes: Mapped[str | None]
    confidence: Mapped[float]
    summary: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    summary_step: Mapped[int | None] = mapped_column(Integer, nullable=True, default=None)


# Link tables for many-to-many relations between memory items.
moment_entities = Table(
    "moment_entities", Base.metadata,
    Column("moment_id", ForeignKey("moments.moment_id"), primary_key=True),
    Column("entity_id", ForeignKey("entities.entity_id"), primary_key=True),
    Index("moment_entities_entity", "entity_id"),
)

event_moments = Table(
    "event_moments", Base.metadata,
    Column("event_id", ForeignKey("events.event_id"), primary_key=True),
    Column("moment_id", ForeignKey("moments.moment_id"), primary_key=True),
    Index("event_moments_moment", "moment_id"),
)


class MomentEvidence(Base):
    """One evidence frame of one moment. Written by frame ID, so SQLite checks it exists."""
    __tablename__ = "moment_evidence"
    __table_args__ = (Index("moment_evidence_frame", "frame_id"),)

    moment_id: Mapped[int] = mapped_column(ForeignKey("moments.moment_id"), primary_key=True)
    frame_id: Mapped[str] = mapped_column(ForeignKey("frames.frame_id"), primary_key=True)


class Moment(Stepped, Base):
    __tablename__ = "moments"
    __table_args__ = (
        CheckConstraint("t_start >= 0", name="t_start_nonneg"),
        CheckConstraint("t_end >= t_start", name="t_order"),
        CheckConstraint("length(caption) > 0", name="caption_nonempty"),
        one_of("level", MOMENT_LEVELS),
        unit_interval("confidence"),
        Index("moments_run_t", "run_id", "t_start"),
    )

    moment_id: Mapped[int] = mapped_column(primary_key=True)    # shown to the planner as m<id>
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"))
    t_start: Mapped[float]                                      # seconds, absolute source time
    t_end: Mapped[float]
    caption: Mapped[str]
    level: Mapped[str]                                          # coarse = survey, fine = attend
    source_tool: Mapped[str]                                    # 'ask_vlm', 'baseline', ...
    confidence: Mapped[float]
    version: Mapped[int] = mapped_column(default=1)             # +1 on every update
    merged_into: Mapped[int | None] = mapped_column(ForeignKey("moments.moment_id"))

    # Write evidence through these link rows (by frame ID) ...
    evidence_links: Mapped[list[MomentEvidence]] = relationship(cascade="all, delete-orphan")
    # ... and read it through this one: the Frame objects, in time order.
    evidence: Mapped[list[Frame]] = relationship(
        secondary="moment_evidence", viewonly=True, order_by="Frame.t")

    entities: Mapped[list[Entity]] = relationship(
        secondary=moment_entities, back_populates="moments")
    events: Mapped[list[Event]] = relationship(
        secondary=event_moments, back_populates="moments")


class Entity(Stepped, Base):
    """A person, animal, object or place. Its evidence comes from its moments."""
    __tablename__ = "entities"
    __table_args__ = (one_of("kind", ENTITY_KINDS),)

    entity_id: Mapped[int] = mapped_column(primary_key=True)    # shown to the planner as en<id>
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"))
    kind: Mapped[str]
    label: Mapped[str]                                          # short name for compact views
    description: Mapped[str | None]
    merged_into: Mapped[int | None] = mapped_column(ForeignKey("entities.entity_id"))

    moments: Mapped[list[Moment]] = relationship(
        secondary=moment_entities, back_populates="entities")


class Event(Stepped, Base):
    """A group of moments, possibly non-contiguous. Its time spans are its moments' ranges."""
    __tablename__ = "events"
    __table_args__ = (unit_interval("confidence"),)

    event_id: Mapped[int] = mapped_column(primary_key=True)     # shown to the planner as ev<id>
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"))
    title: Mapped[str]
    description: Mapped[str | None]
    confidence: Mapped[float]
    merged_into: Mapped[int | None] = mapped_column(ForeignKey("events.event_id"))

    moments: Mapped[list[Moment]] = relationship(
        secondary=event_moments, back_populates="events", order_by="Moment.t_start")


class EdgeEvidence(Base):
    __tablename__ = "edge_evidence"

    edge_id: Mapped[int] = mapped_column(ForeignKey("edges.edge_id"), primary_key=True)
    frame_id: Mapped[str] = mapped_column(ForeignKey("frames.frame_id"), primary_key=True)


class Edge(Base):
    """A relation between two memory items. SQL cannot say 'points to a moment OR an entity',
    so the write layer checks that both ends exist in the same run. Only 'before' is stored:
    A after B is written as B before A."""
    __tablename__ = "edges"
    __table_args__ = (
        one_of("src_type", NODE_TYPES),
        one_of("dst_type", NODE_TYPES),
        one_of("relation", RELATIONS),
        unit_interval("confidence"),
        UniqueConstraint("run_id", "src_type", "src_id", "dst_type", "dst_id", "relation"),
        Index("edges_src", "run_id", "src_type", "src_id"),
        Index("edges_dst", "run_id", "dst_type", "dst_id"),
    )

    edge_id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"))
    src_type: Mapped[str]
    src_id: Mapped[int]
    dst_type: Mapped[str]
    dst_id: Mapped[int]
    relation: Mapped[str]
    confidence: Mapped[float]
    created_step: Mapped[int]

    evidence_links: Mapped[list[EdgeEvidence]] = relationship(cascade="all, delete-orphan")
    evidence: Mapped[list[Frame]] = relationship(
        secondary="edge_evidence", viewonly=True, order_by="Frame.t")


class OpenQuestion(Base):
    """The queue that drives revisits. Questions are not claims, so they need no evidence."""
    __tablename__ = "open_questions"
    __table_args__ = (
        CheckConstraint("priority BETWEEN 1 AND 5", name="priority_range"),  # 5 = most urgent
        one_of("status", QUESTION_STATUSES),
        CheckConstraint("(status = 'open') = (resolved_at_step IS NULL)",
                        name="open_iff_unresolved"),
        Index("open_questions_queue", "run_id", "status", "priority"),
    )

    question_id: Mapped[int] = mapped_column(primary_key=True)  # shown to the planner as q<id>
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"))
    text: Mapped[str]
    reason: Mapped[str]
    priority: Mapped[int]
    status: Mapped[str] = mapped_column(default="open")
    raised_at_step: Mapped[int]
    resolved_at_step: Mapped[int | None]