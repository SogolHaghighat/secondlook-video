"""write_memory and write_summary: the planner's way to write to memory.

Thin translators: argument validation lives in memory/operations.py's operation models
(which write_memory reuses), and the actual logic (SQL, cross-row checks) lives there too.
This file should not grow its own validation logic.
"""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

from ..agent.context import RunContext
from ..memory import operations as memory
from ..memory.operations import (
    FrameId,  # noqa: F401  resolvable when pydantic builds the Tagged* subclasses
)
from ..storage import models
from .registry import ToolError, ToolOutput, register_tool

# ============================================================================ write_memory
# The operation models in operations.py (SetProfile, AddMoment, ...) have no field that says
# which one a given planner call means. To let write_memory accept a *list* of mixed
# operation types in one call and have Pydantic route each to the right model, each
# operation gets a thin tagged subclass that adds one literal "op" field. Pydantic's
# discriminated union then picks the right subclass from that field, and _to_memory_op
# strips it back off before handing the object to memory.apply().

class TaggedSetProfile(memory.SetProfile):
    op: Literal["set_profile"]   # required, so Pydantic's discriminated union can route on it
    topics: list[str] = Field(min_length=1)
    style_notes: str = Field(min_length=1)

class TaggedSetVideoSummary(memory.SetVideoSummary):
    op: Literal["set_video_summary"]

class TaggedAddMoment(memory.AddMoment):
    op: Literal["add_moment"]

#class TaggedUpdateMomentCaption(memory.UpdateMomentCaption): #TODO: this functionality is disabled due to the wrong behaviour of the model in testing - TBC
#    op: Literal["update_moment_caption"]

class TaggedMergeMoments(memory.MergeMoments):
    op: Literal["merge_moments"]

class TaggedAddEntity(memory.AddEntity):
    op: Literal["add_entity"]

class TaggedMergeEntities(memory.MergeEntities):
    op: Literal["merge_entities"]

class TaggedAddEvent(memory.AddEvent):
    op: Literal["add_event"]

class TaggedMergeEvents(memory.MergeEvents):
    op: Literal["merge_events"]

class TaggedAddEdge(memory.AddEdge):
    op: Literal["add_edge"]

class TaggedRaiseQuestion(memory.RaiseQuestion):
    op: Literal["raise_question"]

class TaggedCloseQuestion(memory.CloseQuestion):
    op: Literal["close_question"]


# Maps each tagged wrapper back to its own (untagged) operation model, so the object
# passed to memory.apply() is exactly the type _WRITERS in operations.py expects.
_UNTAGGED_MODEL_FOR: dict[type, type[BaseModel]] = {
    TaggedSetProfile: memory.SetProfile,
    TaggedAddMoment: memory.AddMoment,
    #TaggedUpdateMomentCaption: memory.UpdateMomentCaption,
    TaggedMergeMoments: memory.MergeMoments,
    TaggedAddEntity: memory.AddEntity,
    TaggedMergeEntities: memory.MergeEntities,
    TaggedAddEvent: memory.AddEvent,
    TaggedMergeEvents: memory.MergeEvents,
    TaggedAddEdge: memory.AddEdge,
    TaggedRaiseQuestion: memory.RaiseQuestion,
    TaggedCloseQuestion: memory.CloseQuestion,
    TaggedSetVideoSummary: memory.SetVideoSummary,
}

WriteOperation = Annotated[
    Union[
        TaggedSetProfile, TaggedAddMoment, TaggedMergeMoments , #TaggedUpdateMomentCaption,
        TaggedAddEntity, TaggedMergeEntities, TaggedAddEvent, TaggedMergeEvents,
        TaggedAddEdge, TaggedRaiseQuestion, TaggedCloseQuestion, TaggedSetVideoSummary,
    ],
    Field(discriminator="op"),
]


def _to_memory_op(tagged_operation: BaseModel) -> BaseModel:
    """Strip the "op" tag and rebuild as the plain model memory.apply() expects."""
    untagged_model = _UNTAGGED_MODEL_FOR[type(tagged_operation)]
    return untagged_model.model_validate(tagged_operation.model_dump(exclude={"op"}))

RANGE_TOLERANCE_SECONDS = 0.005


def force_moment_range(operations, moment_range):
    """Set the time range of a single add_moment to the range that was examined.
    Returns the (possibly new) operations and a list of what the planner had proposed
    where that differed. With zero or several add_moment operations nothing is changed."""
    start_seconds, end_seconds = moment_range
    if sum(1 for operation in operations if operation.op == "add_moment") != 1:
        return operations, []
    changed, new_operations = [], []
    for position, operation in enumerate(operations):
        if operation.op == "add_moment" and (
                abs(operation.t_start - start_seconds) > RANGE_TOLERANCE_SECONDS
                or abs(operation.t_end - end_seconds) > RANGE_TOLERANCE_SECONDS):
            changed.append({"operation": position,
                            "planner_t_start": operation.t_start,
                            "planner_t_end": operation.t_end})
            operation = operation.model_copy(
                update={"t_start": start_seconds, "t_end": end_seconds})
        new_operations.append(operation)
    return new_operations, changed


def write_operations(run_context: RunContext, operations: list) -> ToolOutput:
    """Check the phase's write limits, force the examined range onto a single moment, then
    apply every operation in one transaction (all or nothing)."""
    if run_context.write_limits is not None:
        problem = run_context.write_limits.problem_with(operations)
        if problem is not None:
            raise ToolError(problem)
    range_overrides = []
    if run_context.moment_range is not None:
        operations, range_overrides = force_moment_range(operations, run_context.moment_range)

    memory_operations = [_to_memory_op(tagged_op) for tagged_op in operations]

    try:
        with run_context.session_factory.begin() as session:
            written_rows = [
                memory.apply(session, run_context.run_id, run_context.step_number, op)
                for op in memory_operations
            ]
            # summaries are built here, before the session commits and closes
            # (SQLAlchemy expires ORM attributes on commit)
            summaries = [
                _summarize_written_row(tagged_op.op, row)
                for tagged_op, row in zip(operations, written_rows)
            ]
    except memory.WriteRejected as rejection:
        raise ToolError(str(rejection)) from rejection

    data = {"results": summaries}
    if range_overrides:
        data["range_overrides"] = range_overrides
    return ToolOutput(data=data)


class WriteMemoryArguments(BaseModel):
    operations: list[WriteOperation] = Field(
        min_length=1,
        description=(
            "One or more memory operations, written together in one atomic transaction: "
            "if any operation is rejected, none of them are written. Each item needs an "
            "'op' field naming the operation (e.g. 'add_moment') plus that operation's own "
            "fields."
        ),
    )


def _summarize_written_row(operation_name: str, written_row) -> dict:
    """A short, JSON-safe summary of what was written, for the trace and the planner.
    Built while the session is still open -- see the note in write_operations."""
    if written_row is None:
        return {"op": operation_name, "status": "done"}
    if isinstance(written_row, models.VideoProfile):
        return {"op": operation_name, "genre": written_row.genre}
    if isinstance(written_row, models.Moment):
        return {"op": operation_name, "moment_id": written_row.moment_id,
                "t_start": written_row.t_start, "t_end": written_row.t_end}
    if isinstance(written_row, models.Entity):
        return {"op": operation_name, "entity_id": written_row.entity_id,
                "label": written_row.label}
    if isinstance(written_row, models.Event):
        return {"op": operation_name, "event_id": written_row.event_id,
                "title": written_row.title}
    if isinstance(written_row, models.Edge):
        return {"op": operation_name, "edge_id": written_row.edge_id}
    if isinstance(written_row, models.OpenQuestion):
        return {"op": operation_name, "question_id": written_row.question_id,
                "status": written_row.status}
    return {"op": operation_name}  # unreachable given _WRITERS' return types


@register_tool(
    name="write_memory",
    description=(
        "Write one or more validated memory operations, applied atomically: set_profile, "
        "add_moment, merge_moments, add_entity, merge_entities, "
        "add_event, merge_events, add_edge, raise_question, close_question. Writes without "
        "evidence, or with a time range outside the video, are rejected, and nothing in the "
        "call is written."
    ),
    arguments_model=WriteMemoryArguments,
)
def run_write_memory(run_context: RunContext, arguments: WriteMemoryArguments) -> ToolOutput:
    return write_operations(run_context, arguments.operations)


class WriteSummaryArguments(BaseModel):
    summary: str = Field(
        min_length=1,
        description=("The final summary of the whole video, as ONE text. It may have several "
                     "paragraphs separated by blank lines; they all go in this one string."))


@register_tool(
    name="write_summary",
    description="Write the final summary of the video. Call it once. Applied atomically.",
    arguments_model=WriteSummaryArguments,
)
def run_write_summary(run_context: RunContext, arguments: WriteSummaryArguments) -> ToolOutput:
    summary_operation = TaggedSetVideoSummary(op="set_video_summary", summary=arguments.summary)
    return write_operations(run_context, [summary_operation])