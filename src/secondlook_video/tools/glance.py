"""glance: a first, coarse look at the whole video, taken in time windows ("chunks").

The loop calls this tool itself (the planner does not choose it); it is registered so the
call goes through the registry and is traced like every other tool call.

One call over a 30-minute video made the VLM lose its place and loop. Each chunk is a
short window with its own question, so a failure stays local, and the time range of each
window comes from the code instead of from the model.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from ..agent.context import RunContext
from ..config import Settings
from ..timefmt import format_seconds
from ..vlm_client import VLMError
from .registry import ToolError, ToolOutput, register_tool
from .sampling import sample_and_ask


@dataclass(frozen=True)
class GlanceChunk:
    chunk_number: int          # starts at 1
    start_seconds: float
    end_seconds: float


def plan_glance_chunks(duration_seconds: float, chunk_seconds: float) -> list[GlanceChunk]:
    """Split the video into equal windows close to chunk_seconds long. Equal windows
    avoid a tiny last window. A video shorter than about 1.5 chunks stays in one window."""
    chunk_count = max(1, round(duration_seconds / chunk_seconds))
    chunk_length_seconds = duration_seconds / chunk_count
    chunks = []
    for chunk_index in range(chunk_count):
        start_seconds = chunk_index * chunk_length_seconds
        is_last_chunk = chunk_index == chunk_count - 1
        end_seconds = duration_seconds if is_last_chunk else (chunk_index + 1) * chunk_length_seconds
        chunks.append(GlanceChunk(chunk_index + 1, start_seconds, end_seconds))
    return chunks


def compute_line_limit(window_seconds: float, settings: Settings) -> int:
    line_limit = round(window_seconds / 60 * settings.glance_lines_per_minute)
    return max(settings.glance_min_lines, min(line_limit, settings.glance_max_lines))


def format_timestamp(seconds: float) -> str:
    whole_seconds = int(round(seconds))
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{remaining_seconds:02d}"
    return f"{minutes:02d}:{remaining_seconds:02d}"


def build_glance_chunk_question(chunk: GlanceChunk, chunk_count: int, line_limit: int) -> str:
    window_minutes = (chunk.end_seconds - chunk.start_seconds) / 60
    if chunk_count == 1:
        introduction = f"This is a video that is {window_minutes:.1f} minutes long. "
    else:
        introduction = (
            f"This is part {chunk.chunk_number} of {chunk_count} of a longer video; "
            f"this part is {window_minutes:.1f} minutes long. Describe only this part. "
        )
    return (
        introduction
        + "Write one first line that starts with 'Style:' and gives the genre and setting, "
        "and whether the footage is edited with cuts or mostly continuous shots. "
        "Then list what happens in order as a numbered list, one short sentence per line. "
        "Start a new line only when the place or the main activity changes, "
        "not for individual movements. "
        "If something continues or repeats, write it once. "
        "Never write the same sentence twice. "
        f"Use no more than about {line_limit} lines; fewer is fine if there are fewer "
        "distinct scenes. "
    )


def find_duplicate_lines(answer_text: str) -> list[str]:
    """Lines that repeat an earlier line (ignoring the number, case and spacing). In a
    chunk of about 8 lines any exact duplicate is a sign of a loop."""
    seen_lines: set[str] = set()
    duplicate_lines: list[str] = []
    for raw_line in answer_text.splitlines():
        line_text = re.sub(r"^\s*\d+[.)]\s*", "", raw_line).strip().lower()
        if not line_text:
            continue
        if line_text in seen_lines:
            duplicate_lines.append(line_text)
        seen_lines.add(line_text)
    return duplicate_lines


class GlanceArguments(BaseModel):
    frames_per_chunk: int | None = Field(
        default=None, ge=1, le=384,
        description="Override the frames sent per window. Default: the glance_frames_per_chunk setting.",
    )


@register_tool(
    name="glance",
    description=(
        "Take a first, coarse look at the whole video, window by window. Returns a text "
        "description in time order, with the time range of each window."
    ),
    arguments_model=GlanceArguments,
)
def run_glance(run_context: RunContext, arguments: GlanceArguments) -> ToolOutput:
    settings = run_context.settings
    video = run_context.video
    frames_per_chunk_limit = arguments.frames_per_chunk or settings.glance_frames_per_chunk
    chunks = plan_glance_chunks(video.duration, settings.glance_chunk_seconds)

    chunk_texts: list[str] = []
    chunk_summaries: list[dict] = []
    all_evidence_frame_ids: list[str] = []
    warnings: list[str] = []

    for chunk in chunks:
        window_seconds = chunk.end_seconds - chunk.start_seconds
        time_range_label = (f"{format_timestamp(chunk.start_seconds)}-"
                            f"{format_timestamp(chunk.end_seconds)}")
        chunk_label = f"glance part {chunk.chunk_number} of {len(chunks)} ({time_range_label})"
        frame_count = max(1, min(math.ceil(video.base_rate * window_seconds),
                                 frames_per_chunk_limit))
        line_limit = compute_line_limit(window_seconds, settings)

        try:
            vlm_answer = sample_and_ask(
                run_context=run_context,
                video_id=video.video_id,
                start_seconds=chunk.start_seconds,
                end_seconds=chunk.end_seconds,
                frame_count=frame_count,
                question=build_glance_chunk_question(chunk, len(chunks), line_limit),
                max_output_tokens=settings.glance_max_output_tokens,
            )
        except (ToolError, VLMError) as chunk_error:
            warnings.append(f"{chunk_label} failed: {chunk_error}")
            chunk_summaries.append({"chunk_number": chunk.chunk_number, "failed": True})
            continue

        warnings.extend(f"{chunk_label}: {warning}" for warning in vlm_answer.warnings)
        duplicate_lines = find_duplicate_lines(vlm_answer.answer_text)
        if duplicate_lines:
            warnings.append(f"{chunk_label} repeats itself ({len(duplicate_lines)} duplicate "
                            f"lines); its later lines are unreliable")

        chunk_texts.append(f"[{time_range_label}]\n{vlm_answer.answer_text.strip()}")
        all_evidence_frame_ids.extend(vlm_answer.evidence_frame_ids)
        chunk_summaries.append({
            "chunk_number": chunk.chunk_number,
            "start_seconds": format_seconds(chunk.start_seconds),
            "end_seconds": format_seconds(chunk.end_seconds),
            "frames_sent": len(vlm_answer.evidence_frame_ids),
            "line_limit": line_limit,
            "numbered_lines": len(re.findall(r"^\s*\d+[.)]", vlm_answer.answer_text, re.MULTILINE)),
            "duplicate_lines": len(duplicate_lines),
        })

    if not chunk_texts:
        raise ToolError("glance failed for every part: " + "; ".join(warnings))

    return ToolOutput(
        data={
            "profile_text": "\n\n".join(chunk_texts),
            # dict.fromkeys removes frames shared by neighbouring windows, keeping order
            "evidence_frame_ids": list(dict.fromkeys(all_evidence_frame_ids)),
            "chunks": chunk_summaries,
        },
        warnings=warnings,
    )