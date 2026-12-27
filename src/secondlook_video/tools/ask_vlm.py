"""ask_vlm: ask a targeted question about one time range of the video.

Used by Survey (one question per segment) and Attend (a narrow range and a sharp
question). The answer plus its evidence frames are written back to memory in the next step.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from ..agent.context import RunContext
from ..timefmt import format_seconds
from .registry import ToolError, ToolOutput, register_tool
from .sampling import sample_and_ask


class AskVlmArguments(BaseModel):
    start_seconds: float = Field(ge=0, description="Start of the time range to look at.")
    end_seconds: float = Field(gt=0, description="End of the time range to look at.")
    question: str = Field(min_length=1,
                          description="A specific, answerable question about this time range.")
    frame_count: int | None = Field(
        default=None, ge=1, le=384,
        description="Optional. Leave it out to use the standard number of frames.",
    )


@register_tool(
    name="ask_vlm",
    description=(
        "Ask a targeted question about a time range of the video. "
        "Returns an answer plus the frame IDs used as evidence."
    ),
    arguments_model=AskVlmArguments,
)
def run_ask_vlm(run_context: RunContext, arguments: AskVlmArguments) -> ToolOutput:
    video_duration_seconds = run_context.video.duration
    clamp_warnings: list[str] = []

    if arguments.start_seconds >= arguments.end_seconds:
        raise ToolError("start_seconds must be before end_seconds")
    if arguments.start_seconds >= video_duration_seconds:
        raise ToolError(
            f"start_seconds ({arguments.start_seconds}) is at or past the video's "
            f"duration ({format_seconds(video_duration_seconds)}s)"
        )

    end_seconds = arguments.end_seconds
    if end_seconds > video_duration_seconds:
        clamp_warnings.append(
            f"end_seconds {end_seconds} is past the video's duration; "
            f"clamped to {format_seconds(video_duration_seconds)}"
        )
        end_seconds = video_duration_seconds

    if arguments.frame_count is None:
        frame_count = run_context.settings.ask_vlm_default_frames
    else:
        frame_count = arguments.frame_count

    vlm_answer = sample_and_ask(
        run_context=run_context,
        video_id=run_context.video.video_id,
        start_seconds=arguments.start_seconds,
        end_seconds=end_seconds,
        frame_count=frame_count,
        question=arguments.question,
    )

    return ToolOutput(
        data={
            "answer": vlm_answer.answer_text,
            "start_seconds": arguments.start_seconds,
            "end_seconds": end_seconds,        # the value actually used
            "evidence_frame_ids": vlm_answer.evidence_frame_ids,
            "evidence_timestamps": vlm_answer.evidence_timestamps,
        },
        warnings=clamp_warnings + vlm_answer.warnings,
    )