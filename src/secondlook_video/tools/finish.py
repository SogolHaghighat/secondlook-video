"""finish: end the exploration and state the reason.

Registered, but no phase of the current agent offers it: the loop ends itself (critic
verdict, budgets, round cap, nothing new to notice; see agent/loop.py). Kept for future
agents that should be able to end the loop themselves. Calling it only returns the reason;
a loop that offers it must check for it and stop. Its signature may change.
"""
from pydantic import BaseModel, Field

from ..agent.context import RunContext
from .registry import ToolOutput, register_tool


class FinishArguments(BaseModel):
    reason: str = Field(min_length=1, description="Why exploration is complete.")


@register_tool(
    name="finish",
    description="End the exploration and state the reason.",
    arguments_model=FinishArguments,
)
def run_finish(run_context: RunContext, arguments: FinishArguments) -> ToolOutput:
    return ToolOutput(data={"reason": arguments.reason})
