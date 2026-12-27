"""read_memory: read a compact view of memory on demand.

Registered, but no phase of the current agent offers it: the prompts already carry the
memory views (agent/prompt_builder.py). Kept for future agents that need to read memory
themselves. Its signature and views may change.

A thin translator: the reading and rendering live in memory/views.py.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from ..agent.context import RunContext
from ..memory import views
from .registry import ToolError, ToolOutput, register_tool


class MemoryView(str, Enum):
    overview = "overview"
    timeline = "timeline"
    entity = "entity"
    open_questions = "open_questions"


class TimelineLevel(str, Enum):
    coarse = "coarse"
    fine = "fine"
    both = "both"


class ReadMemoryArguments(BaseModel):
    view: MemoryView
    level: TimelineLevel = Field(
        default=TimelineLevel.both,
        description="timeline view only: restrict to 'coarse' or 'fine' moments, or 'both'.",
    )
    page_number: int = Field(
        default=0, ge=0,
        description="timeline view only: which page to return, 0-indexed.",
    )
    entity_id: int | None = Field(
        default=None, description="entity view only: which entity to read.",
    )


@register_tool(
    name="read_memory",
    description=(
        "Read a compact view of memory: 'overview' (profile + counts), "
        "'timeline' (moments, paged, optionally filtered by level), "
        "'entity' (one entity and its moments), or 'open_questions' (the current queue)."
    ),
    arguments_model=ReadMemoryArguments,
)
def run_read_memory(run_context: RunContext, arguments: ReadMemoryArguments) -> ToolOutput:
    with run_context.session_factory() as session:
        if arguments.view == MemoryView.overview:
            overview = views.read_overview(session, run_context.run_id)
            return ToolOutput(data={"text": views.render_overview(overview)})

        if arguments.view == MemoryView.timeline:
            level = None if arguments.level == TimelineLevel.both else arguments.level.value
            moments = views.read_timeline(session, run_context.run_id, level=level)
            pages = views.render_timeline(moments)
            if arguments.page_number >= len(pages):
                raise ToolError(
                    f"page_number {arguments.page_number} is out of range "
                    f"({len(pages)} page(s) available)"
                )
            return ToolOutput(data={
                "text": pages[arguments.page_number],
                "page_number": arguments.page_number,
                "total_pages": len(pages),
            })

        if arguments.view == MemoryView.entity:
            if arguments.entity_id is None:
                raise ToolError("entity view requires entity_id")
            entity = views.read_entity(session, run_context.run_id, arguments.entity_id)
            return ToolOutput(data={"text": views.render_entity(entity)})

        if arguments.view == MemoryView.open_questions:
            questions = views.read_open_questions(session, run_context.run_id)
            return ToolOutput(data={"text": views.render_open_questions(questions)})

        raise ToolError(f"unhandled view {arguments.view}")  # unreachable given the Enum
