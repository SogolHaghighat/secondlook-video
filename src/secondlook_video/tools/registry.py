"""Tool registry: the single path for every tool call.

call_tool = look up, validate arguments, execute, write the trace record.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from pydantic import BaseModel, ValidationError

from ..agent.context import RunContext
from ..vlm_client import VLMError


class ToolError(RuntimeError):
    """Raised by a tool for an expected failure the planner can react to
    (for example a time range outside the video, or a rejected memory write)."""


@dataclass
class ToolOutput:
    """What a tool function returns."""
    data: dict
    warnings: list[str] = field(default_factory=list)   # e.g. "VLM answer was cut off"


@dataclass
class ToolResult:
    """What call_tool returns to the loop."""
    status: str    # "ok", "invalid_arguments", "unknown_tool", "failed", "crashed"
    data: dict = field(default_factory=dict)
    error_message: str | None = None
    warnings: list[str] = field(default_factory=list)
    latency_seconds: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.status == "ok"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    arguments_model: type[BaseModel]
    tool_function: Callable[[RunContext, BaseModel], ToolOutput]


_registered_tools: dict[str, ToolSpec] = {}


def register_tool(name: str, description: str, arguments_model: type[BaseModel]):
    """Decorator. The decorated function takes (run_context, arguments) and returns ToolOutput."""
    def decorator(tool_function):
        if name in _registered_tools:
            raise ValueError(f"tool '{name}' is already registered")
        _registered_tools[name] = ToolSpec(name, description, arguments_model, tool_function)
        return tool_function
    return decorator


def export_tool_schemas(tool_names: list[str] | None = None) -> list[dict]:
    """Tool definitions in the OpenAI function-calling format, for the planner.
    Pass `tool_names` to offer only some tools (for example per phase)."""
    if tool_names is not None:
        unregistered_names = [name for name in tool_names if name not in _registered_tools]
        if unregistered_names:
            raise ValueError(
                f"tool(s) not registered: {', '.join(unregistered_names)}. "
                f"Is the module that defines them imported before the run starts?")

    selected_specs = [
        spec for spec in _registered_tools.values()
        if tool_names is None or spec.name in tool_names
    ]
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.arguments_model.model_json_schema(),
            },
        }
        for spec in selected_specs
    ]


def call_tool(run_context: RunContext, tool_name: str, raw_arguments: dict) -> ToolResult:
    """Run one tool call and write its trace record.

    Expected problems come back as a ToolResult (so the planner can retry).
    An unexpected exception is written to the trace as "crashed" and then re-raised,
    so bugs are not hidden.
    """
    start_time = time.perf_counter()
    try:
        result = _validate_and_execute(run_context, tool_name, raw_arguments)
    except Exception as unexpected_error:
        crashed_result = ToolResult(
            status="crashed",
            error_message=f"{type(unexpected_error).__name__}: {unexpected_error}",
            latency_seconds=time.perf_counter() - start_time,
        )
        _write_step_record(run_context, tool_name, raw_arguments, crashed_result)
        raise
    result.latency_seconds = time.perf_counter() - start_time
    _write_step_record(run_context, tool_name, raw_arguments, result)
    return result


def _validate_and_execute(run_context: RunContext, tool_name: str,
                          raw_arguments: dict) -> ToolResult:
    tool_spec = _registered_tools.get(tool_name)
    if tool_spec is None:
        available_names = ", ".join(sorted(_registered_tools))
        return ToolResult(
            status="unknown_tool",
            error_message=f"unknown tool '{tool_name}'. Available tools: {available_names}",
        )

    try:
        arguments = tool_spec.arguments_model.model_validate(raw_arguments)
    except ValidationError as validation_error:
        return ToolResult(
            status="invalid_arguments",
            error_message=format_validation_error(validation_error),
        )

    try:
        tool_output = tool_spec.tool_function(run_context, arguments)
    except (ToolError, VLMError) as expected_error:
        return ToolResult(status="failed", error_message=str(expected_error))

    return ToolResult(status="ok", data=tool_output.data, warnings=tool_output.warnings)


def format_validation_error(validation_error: ValidationError) -> str:
    """One short line the planner can read and fix."""
    problems = []
    for error_detail in validation_error.errors():
        argument_path = ".".join(str(part) for part in error_detail["loc"]) or "(arguments)"
        if error_detail["type"] == "union_tag_not_found":
            problems.append(
                f"{argument_path}: missing the 'op' field. Every operation needs "
                f"'op' set to its operation name, for example \"op\": \"add_moment\""
            )
        else:
            problems.append(f"{argument_path}: {error_detail['msg']}")
    return "; ".join(problems)


def _write_step_record(run_context: RunContext, tool_name: str,
                       raw_arguments: dict, result: ToolResult) -> None:
    if run_context.trace_logger is None:
        return
    run_context.trace_logger.write_record(
        "tool_step",
        run_id=run_context.run_id,
        step_number=run_context.step_number,
        tool_name=tool_name,
        arguments=raw_arguments,            # exactly what the planner sent
        status=result.status,
        data=result.data,                   # full output
        error_message=result.error_message,
        warnings=result.warnings,
        latency_seconds=round(result.latency_seconds, 3),
        budgets=asdict(run_context.budgets),
    )


def get_tool_spec(tool_name: str) -> ToolSpec | None:
    """Public lookup, for callers (the planner client) that need a tool's
    arguments_model before calling call_tool, e.g. to validate a proposed
    call locally and retry, without executing anything."""
    return _registered_tools.get(tool_name)