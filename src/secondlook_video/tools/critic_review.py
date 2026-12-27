"""critic_review: the critic's only tool, offered in the critic phase.

The handler writes the gap questions itself (with the range put into the question text and
a priority set by the program), so a rejected call writes nothing; the loop only reads the
verdict.
"""
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..agent.context import RunContext
from ..memory import operations
from ..timefmt import format_seconds
from .registry import ToolError, ToolOutput, register_tool


class GapQuestionArguments(BaseModel):
    t_start: float = Field(ge=0, description="Start of the stretch to look at again, in seconds of source time.")
    t_end: float = Field(ge=0, description="End of the stretch, in seconds. Must be after t_start and not past the end of the video.")
    text: str = Field(
        min_length=1,
        description="A question about this stretch that can be answered by looking at the footage. "
                    "Do not state in the question what you assume is there.")
    reason: str = Field(
        min_length=1,
        description="Why this stretch matters, based on what the timeline shows (or fails to show) for it.")

    @model_validator(mode="after")
    def _check_range_order(self) -> "GapQuestionArguments":
        if self.t_end <= self.t_start:
            raise ValueError("t_end must be greater than t_start")
        return self


class CriticReviewArguments(BaseModel):
    verdict: Literal["continue", "stop"] = Field(
        description="'continue' to let the agent keep noticing and attending; 'stop' to end the "
                    "exploration and go on to consolidation.")
    reason: str = Field(min_length=1, description="Why, in two or three sentences. This is logged for the person inspecting the run.")
    gap_questions: list[GapQuestionArguments] = Field(
        default_factory=list,
        description="Stretches that should be looked at again. Only with verdict 'continue'. "
                    "The limit is given under 'This step'. Leave empty when no uncovered stretch matters.")

    @model_validator(mode="after")
    def _check_stop_has_no_gap_questions(self) -> "CriticReviewArguments":
        if self.verdict == "stop" and self.gap_questions:
            raise ValueError("a 'stop' verdict cannot ask gap questions; use 'continue' or leave gap_questions empty")
        return self


def _gap_question_text(gap_question: GapQuestionArguments) -> str:
    """The text of the open question raised for one gap question. The range is added here, in code,
    so the model cannot leave it out and Attend can read it from the question."""
    return (f"Look closely at {format_seconds(gap_question.t_start)} to {format_seconds(gap_question.t_end)} "
            f"of the video. {gap_question.text}")


@register_tool(
    name="critic_review",
    description=(
        "Give your review of the exploration so far: 'continue' or 'stop', your reason, and optionally "
        "gap questions for stretches of the video that should be looked at again. Each gap question is "
        "added to the open questions with a priority set by the program. A time range outside the "
        "video is rejected, and nothing in the call is written."
    ),
    arguments_model=CriticReviewArguments,
)
def run_critic_review(run_context: RunContext, arguments: CriticReviewArguments) -> ToolOutput:
    max_gap_questions = run_context.settings.critic_max_gap_questions
    if len(arguments.gap_questions) > max_gap_questions:
        raise ToolError(
            f"too many gap questions: {len(arguments.gap_questions)} given, at most "
            f"{max_gap_questions} allowed. Keep the ones that matter most.")

    video_duration = run_context.video.duration
    for gap_question in arguments.gap_questions:
        if gap_question.t_end > video_duration:
            raise ToolError(
                f"gap question range {gap_question.t_start}-{gap_question.t_end}s is outside "
                f"the video (0-{video_duration}s)")

    gap_priority = run_context.settings.critic_gap_question_priority
    try:
        with run_context.session_factory.begin() as session:
            written_questions = [
                operations.apply(
                    session, run_context.run_id, run_context.step_number,
                    operations.RaiseQuestion(
                        text=_gap_question_text(gap_question),
                        reason=gap_question.reason,
                        priority=gap_priority))
                for gap_question in arguments.gap_questions
            ]
            # read the ids before the session commits and closes (see write_memory.py)
            gap_question_ids = [question.question_id for question in written_questions]
    except operations.WriteRejected as rejection:
        raise ToolError(str(rejection)) from rejection

    return ToolOutput(data={
        "verdict": arguments.verdict,
        "reason": arguments.reason,
        "gap_question_ids": gap_question_ids,
    })