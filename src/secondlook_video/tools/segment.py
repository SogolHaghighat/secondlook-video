"""segment: split a time range into pieces for the Survey step.

Two strategies:
  - fixed_length: even-width segments. The planner supplies a target count or a
    target duration (e.g. "5 segments" from a 5-topic glance profile); if it
    supplies neither, we fall back to a default target duration.
  - shot_boundary: cut at detected shot changes in the re-encoded (CFR) video.
    Good for edited content with real cuts; a single continuous shot (e.g. a
    static-camera nature clip) may return very few segments, which is an
    expected result, not an error, for the planner to notice.

Boundary refinement (splitting a segment further because it turned out to cover
two different things) is NOT done here. That happens through the normal
Notice/Attend cycle: ask_vlm on a narrower sub-range writes a finer Moment over
the coarse one.
"""
from __future__ import annotations

import math
from enum import Enum

from pydantic import BaseModel, Field, model_validator

from ..agent.context import RunContext
from ..timefmt import format_seconds
from .registry import ToolError, ToolOutput, register_tool

# Used only when fixed_length gets neither a target count nor a target duration.
DEFAULT_SEGMENT_SECONDS = 120.0
SEGMENT_END_TOLERANCE_SECONDS = 0.1


class SegmentStrategy(str, Enum):
    fixed_length = "fixed_length"
    shot_boundary = "shot_boundary"


class SegmentArguments(BaseModel):
    strategy: SegmentStrategy
    start_seconds: float = Field(default=0.0, ge=0)
    end_seconds: float | None = Field(
        default=None, description="Defaults to the video's full duration."
    )
    scenes_counted: int = Field(
        ge=0,
        description="How many distinct scenes or stories are in the scene list from your "
                    "plan, counted before choosing target_segment_count.",
    )
    target_segment_seconds: float | None = Field(
        default=None, gt=0,
        description="fixed_length only: alternative to target_segment_count. "
                    "Ignored if target_segment_count is also given."
    )
    target_segment_count: int | None = Field(
        default=None, ge=1,
        description="fixed_length only: split the range into roughly this many equal segments."
    )
    reason: str = Field(
        min_length=1,
        description="One sentence: why this strategy and segment count for this video.",
    )

    @model_validator(mode="after")
    def check_range(self) -> "SegmentArguments":
        if self.end_seconds is not None and self.start_seconds >= self.end_seconds:
            raise ValueError("start_seconds must be before end_seconds")
        return self


@register_tool(
    name="segment",
    description=(
        "Split a time range into segments for the Survey step, using either "
        "fixed_length (even-width, count or duration chosen by the caller) "
        "or shot_boundary (cuts at detected shot changes)."
    ),
    arguments_model=SegmentArguments,
)
def run_segment(run_context: RunContext, arguments: SegmentArguments) -> ToolOutput:
    video_duration_seconds = run_context.video.duration
    clamp_warnings: list[str] = []
    end_seconds = arguments.end_seconds or video_duration_seconds

    overshoot = end_seconds - video_duration_seconds
    if overshoot > SEGMENT_END_TOLERANCE_SECONDS:
        raise ToolError(
            f"end_seconds ({format_seconds(end_seconds)}) is past the video's duration "
            f"({format_seconds(video_duration_seconds)}s)."
        )
    if overshoot > 0:
        end_seconds = video_duration_seconds
        clamp_warnings.append(
            f"end_seconds was {overshoot:.2f}s past the video's duration and was clamped to it."
        )

    if arguments.strategy == SegmentStrategy.fixed_length:
        segment_bounds = _fixed_length_segments(
            start_seconds=arguments.start_seconds,
            end_seconds=end_seconds,
            target_segment_count=arguments.target_segment_count,
            target_segment_seconds=arguments.target_segment_seconds,
        )
    else:   # shot_boundary
        segment_bounds = _shot_boundary_segments(
            run_context=run_context,
            start_seconds=arguments.start_seconds,
            end_seconds=end_seconds,
        )

    return ToolOutput(data={
        "strategy": arguments.strategy.value,
        "segments": [
            {"start_seconds": start, "end_seconds": end}
            for start, end in segment_bounds
        ],
    }, warnings=clamp_warnings)


def _fixed_length_segments(start_seconds: float, end_seconds: float,
                           target_segment_count: int | None,
                           target_segment_seconds: float | None) -> list[tuple[float, float]]:
    """Split [start_seconds, end_seconds) into equal-width segments.

    Priority: an explicit count wins; otherwise use the target duration; otherwise
    fall back to DEFAULT_SEGMENT_SECONDS. The last segment absorbs any remainder,
    so segments may differ slightly in width rather than leaving a tiny leftover.
    """
    total_seconds = end_seconds - start_seconds

    if target_segment_count is not None:
        segment_count = target_segment_count
    else:
        segment_width = target_segment_seconds or DEFAULT_SEGMENT_SECONDS
        segment_count = max(1, math.ceil(total_seconds / segment_width))

    segment_width = total_seconds / segment_count
    bounds = []
    for segment_index in range(segment_count):
        segment_start = start_seconds + segment_index * segment_width
        is_last_segment = segment_index == segment_count - 1
        segment_end = end_seconds if is_last_segment else segment_start + segment_width
        bounds.append((segment_start, segment_end))
    return bounds


def _shot_boundary_segments(run_context: RunContext, start_seconds: float,
                            end_seconds: float) -> list[tuple[float, float]]:
    """Detect shot changes in the re-encoded (CFR) video and cut at each one.

    Returns one segment per shot within [start_seconds, end_seconds). If no cuts
    are detected in the range, returns a single segment spanning the whole range,
    which is a valid (if uninformative) result for the planner to act on.
    """
    # Imported here: PySceneDetect is slow to import and only this strategy needs it.
    from scenedetect import ContentDetector, detect

    cfr_video_path = run_context.frame_index.root / run_context.video.cfr_path
    scene_list = detect(str(cfr_video_path), ContentDetector())

    shot_bounds = [
        (scene_start.seconds, scene_end.seconds)
        for scene_start, scene_end in scene_list
        if scene_end.seconds > start_seconds and scene_start.seconds < end_seconds
    ]

    if not shot_bounds:
        return [(start_seconds, end_seconds)]

    # Clip the first and last detected shots to the requested range.
    first_start, first_end = shot_bounds[0]
    shot_bounds[0] = (max(first_start, start_seconds), first_end)
    last_start, last_end = shot_bounds[-1]
    shot_bounds[-1] = (last_start, min(last_end, end_seconds))

    return shot_bounds