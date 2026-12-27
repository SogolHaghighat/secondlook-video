"""Shared logic for calling the VLM from a tool.

`ask_vlm` and `glance` both need to: sample frames, send them to the Molmo2 server,
count the call against the budget, and warn if the answer was cut off. Keeping this
in one function means a fix here applies to both tools automatically.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..agent.context import RunContext
from .registry import ToolError


@dataclass
class VLMAnswer:
    """What sample_and_ask returns to a tool: the answer text plus its evidence."""
    answer_text: str
    evidence_frame_ids: list[str]
    evidence_timestamps: list[float]
    warnings: list[str] = field(default_factory=list)


# Catching repetition loops in VLM answers
MIN_REPEATED_SENTENCE_CHARACTERS = 25   # shorter sentences repeat legitimately

DANGLING_LIST_NUMBER = re.compile(r"\s*\d+[.)]\s*")

def trim_repetition(text: str, max_repeats: int = 2) -> tuple[str, bool]:
    """Cut a degenerate loop and keep the line structure. Returns (text, was_trimmed).
    Sentences are compared with whitespace and case removed, so spacing glitches do not
    hide a loop. The text is cut just before the first sentence that would occur more than
    max_repeats times; a list number left alone at the end of the cut is dropped."""
    occurrence_counts: dict[str, int] = {}
    kept_lines: list[str] = []
    for line in text.splitlines():
        kept_sentences: list[str] = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            sentence_key = re.sub(r"\s+", "", sentence.lower())
            if len(sentence_key) >= MIN_REPEATED_SENTENCE_CHARACTERS:
                occurrence_counts[sentence_key] = occurrence_counts.get(sentence_key, 0) + 1
                if occurrence_counts[sentence_key] > max_repeats:
                    partial_line = " ".join(kept_sentences)
                    if partial_line and not DANGLING_LIST_NUMBER.fullmatch(partial_line):
                        kept_lines.append(partial_line)
                    return "\n".join(kept_lines), True
            kept_sentences.append(sentence)
        kept_lines.append(" ".join(kept_sentences))
    return text, False


def sample_and_ask(run_context: RunContext, video_id: str, start_seconds: float,
                    end_seconds: float, frame_count: int, question: str,
                    max_output_tokens: int | None = None) -> VLMAnswer:
    """Sample up to `frame_count` frames evenly over [start_seconds, end_seconds] and
    ask the VLM `question` about them.

    The frame IDs sent become the evidence for whatever memory write follows: every
    memory item must point to the frames it came from.

    Raises ToolError if the VLM-call budget is already used up, or if no frames exist
    in the requested range (for example, an empty range or one outside the video).
    """
    budget_problem = run_context.budgets.exhausted_reason()
    if budget_problem is not None:
        raise ToolError(f"cannot call the VLM: {budget_problem} is used up")

    sampled_frames = run_context.frame_index.sample(
        video_id, start_seconds, end_seconds, frame_count
    )
    if not sampled_frames:
        raise ToolError(f"no frames found between {start_seconds}s and {end_seconds}s")

    video_frames_part = run_context.frame_index.video_frames_part(sampled_frames)

    vlm_result = run_context.vlm_client.ask(
        video_frames_part=video_frames_part,
        question=question,
        max_output_tokens=max_output_tokens,
    )
    run_context.budgets.vlm_calls_used += 1

    token_limit = max_output_tokens or run_context.vlm_client.max_output_tokens
    warnings: list[str] = []
    answer_text = vlm_result.text
    was_trimmed = False
    if vlm_result.truncated:
        answer_text, was_trimmed = trim_repetition(vlm_result.text)

    if was_trimmed:
        warnings.append(
            f"VLM answer fell into a repetition loop and hit the {token_limit}-token "
            f"limit; it was trimmed from {len(vlm_result.text)} to {len(answer_text)} "
            f"characters and covers only the part before the repetition"
        )
    elif vlm_result.truncated:
        warnings.append(f"VLM answer was cut off at the {token_limit}-token limit")

    return VLMAnswer(
        answer_text=answer_text,
        evidence_frame_ids=[frame.frame_id for frame in sampled_frames],
        evidence_timestamps=[frame.t for frame in sampled_frames],
        warnings=warnings,
    )