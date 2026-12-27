"""RunContext: everything a tool needs, passed as `run_context`."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy.orm import sessionmaker

from ..config import Settings
from ..storage.frames import FrameIndex
from ..vlm_client import VLMClient

if TYPE_CHECKING:
    from ..storage.models import Video
    from ..tracing.logger import TraceLogger


@dataclass
class Budgets:
    max_steps: int
    max_vlm_calls: int
    max_planner_tokens: int
    consolidation_max_planner_tokens: int
    # counters
    steps_used: int = 0
    vlm_calls_used: int = 0
    planner_tokens_used: int = 0
    exploration_planner_tokens_used: int | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "Budgets":
        return cls(
            max_steps=settings.max_steps,
            max_vlm_calls=settings.max_vlm_calls,
            max_planner_tokens=settings.max_planner_tokens,
            consolidation_max_planner_tokens=settings.consolidation_max_planner_tokens
        )

    def start_consolidation(self) -> None:
        """Call once, after the Notice/Attend cycle and before consolidation."""
        self.exploration_planner_tokens_used = self.planner_tokens_used

    def consolidation_exhausted_reason(self) -> str | None:
        """Consolidation's own check; exhausted_reason() stays the exploration check."""
        if self.exploration_planner_tokens_used is None:
            raise RuntimeError("start_consolidation() has not been called")
        used = self.planner_tokens_used - self.exploration_planner_tokens_used
        if used >= self.consolidation_max_planner_tokens:
            return "consolidation token budget"
        return None

    def exhausted_reason(self) -> str | None:
        """Return the reason a budget is used up, or None."""
        if self.steps_used >= self.max_steps:
            return "step budget"
        if self.vlm_calls_used >= self.max_vlm_calls:
            return "VLM call budget"
        if self.planner_tokens_used >= self.max_planner_tokens:
            return "planner token budget"
        return None

    def usage_lines(self) -> list[str]:
        """Budget use as short lines, for the critic's progress report."""
        return [
            f"steps: {self.steps_used} of {self.max_steps}",
            f"VLM calls: {self.vlm_calls_used} of {self.max_vlm_calls}",
            f"planner tokens: {self.planner_tokens_used} of {self.max_planner_tokens}",
        ]


@dataclass(frozen=True)
class WriteLimits:
    """What one phase may do with write_memory; checked before anything is written."""
    allowed_ops: tuple[str, ...] | None = None
    max_operations: int | None = None

    def problem_with(self, operations) -> str | None:
        if self.allowed_ops is not None:
            not_allowed = sorted({operation.op for operation in operations
                                  if operation.op not in self.allowed_ops})
            if not_allowed:
                return (f"this step may only use {', '.join(self.allowed_ops)} operations, "
                        f"and you used {', '.join(not_allowed)}.")
        if self.max_operations is not None and len(operations) > self.max_operations:
            return (f"this step takes at most {self.max_operations} operation(s), "
                    f"and you sent {len(operations)}.")
        return None


@dataclass
class RunContext:
    video: "Video"
    frame_index: FrameIndex
    session_factory: sessionmaker   # memory writes: `with run_context.session_factory.begin() as session:`
    run_id: str                     # row in `runs`
    vlm_client: VLMClient
    settings: Settings
    budgets: Budgets
    trace_logger: "TraceLogger | None" = None
    step_number: int = 0
    versions: dict = field(default_factory=dict)  # non-secret settings
    current_plan: str | None = None
    glance_text: str | None = None
    glance_warnings: list[str] = field(default_factory=list)
    recent_step_summaries: deque = field(default_factory=lambda: deque(maxlen=8))  # TODO: maxlen 8 is a placeholder
    write_limits: "WriteLimits | None" = None     # set by decide_and_execute for the length of one call
    moment_range: tuple[float, float] | None = None   # set by decide_and_execute: the examined range

    @classmethod
    def create(cls, *, video, frame_index: FrameIndex, session_factory: sessionmaker,
               run_id: str, settings: Settings,
               vlm_client: VLMClient | None = None,
               trace_logger: "TraceLogger | None" = None) -> "RunContext":
        return cls(
            video=video,
            frame_index=frame_index,
            session_factory=session_factory,
            run_id=run_id,
            vlm_client=vlm_client or VLMClient.from_settings(settings),
            settings=settings,
            budgets=Budgets.from_settings(settings),
            trace_logger=trace_logger,
            versions=settings.for_trace(),   # never contains the API key
        )

    def start_next_step(self) -> int:
        self.step_number += 1
        self.budgets.steps_used += 1
        return self.step_number

    def record_step_summary(self, summary: str) -> None:
        """One short line per completed step, for the next prompt's
        'recent steps' context. The loop calls this after each registry.call_tool."""
        self.recent_step_summaries.append(summary)