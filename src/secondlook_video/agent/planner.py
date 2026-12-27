"""The planner client: wraps the OpenAI-compatible API for GLM-5.3-Flash.

Two jobs, kept separate:
  - decide_tool_call(...) -- the planner must call exactly one tool (or may decline,
    where the phase allows it). If the model's response is malformed (bad JSON, wrong
    field, unknown tool, more than one tool call), this retries *within the API
    conversation* using the same validation the registry would apply, so a
    self-correctable mistake doesn't cost a wasted registry/trace cycle. It never
    executes a tool itself -- it only returns a tool name and arguments for the loop
    to pass to registry.call_tool.
  - write_plan(...) -- free text, no tools. Used for the Plan step, where the
    planner writes a short human-readable statement of intent for the UI/trace,
    not a tool call.

Neither method touches RunContext or the registry's execution path. Budget
accounting (planner_tokens_used) is the loop's job, using the token counts
returned here.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import openai
from openai import OpenAI
from pydantic import ValidationError

from ..config import Settings
from ..tools import registry


class PlannerError(RuntimeError):
    def __init__(self, message: str, last_error_message: str | None = None,
                 prompt_tokens: int = 0, completion_tokens: int = 0,
                 reasoning_text: str | None = None,
                 rejected_attempts: list[dict] | None = None):
        super().__init__(message)
        self.last_error_message = last_error_message
        self.prompt_tokens = prompt_tokens          # tokens spent on the failed attempts
        self.completion_tokens = completion_tokens
        self.reasoning_text = reasoning_text
        self.rejected_attempts: list[dict] = rejected_attempts or []


@dataclass
class PlannerDecision:
    tool_name: str | None            # None = the planner declined (require_tool_call=False only)
    raw_arguments: dict
    retries_used: int
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    reasoning_effort: str
    response_text: str | None = None  # the model's plain text, e.g. why it declined
    reasoning_text: str | None = None      # from reasoning_content

    @property
    def declined(self) -> bool:
        return self.tool_name is None


@dataclass
class PlannerText:
    """A free-text planner response (the Plan step), no tool call."""
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    reasoning_effort: str
    reasoning_text: str | None = None      # from reasoning_content


@dataclass
class _ConversationTurn:
    """Internal bookkeeping across retry attempts within one decide_tool_call call."""
    messages: list[dict] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_seconds: float = 0.0


class PlannerClient:
    def __init__(self, base_url: str, api_key: str, model_name: str,
                 default_reasoning_effort: str, timeout_seconds: float):
        self.model_name = model_name
        self.default_reasoning_effort = default_reasoning_effort
        # One automatic retry for network errors; malformed answers are retried in decide_tool_call.
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_seconds,
                              max_retries=1)

    @classmethod
    def from_settings(cls, settings: Settings) -> "PlannerClient":
        settings.require_planner()
        return cls(
            base_url=settings.planner_base_url,
            api_key=settings.planner_api_key,
            model_name=settings.planner_model,
            default_reasoning_effort=settings.planner_reasoning_effort,
            timeout_seconds=settings.planner_timeout_seconds,
        )

    # ------------------------------------------------------------------ tool calls

    def decide_tool_call(self, system_prompt: str, user_prompt: str,
                     tool_names: list[str], reasoning_effort: str | None = None,
                     max_retries: int = 2,
                     require_tool_call: bool = True) -> PlannerDecision | None:
        """Ask the planner to call one of `tool_names`.

        require_tool_call=True (default): the model must call exactly one tool.
        A response with no tool call is treated as malformed and retried, same
        as before.

        require_tool_call=False: the model may decline by returning plain text
        instead (e.g. "nothing new to notice this round"). That is a valid
        outcome, not an error -- this returns None rather than raising. Still
        validates and retries if the model DOES attempt a tool call but gets the
        shape wrong.
        """
        effort = reasoning_effort or self.default_reasoning_effort
        turn = _ConversationTurn(messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])
        tool_schemas = registry.export_tool_schemas(tool_names)
        tool_choice = "required" if require_tool_call else "auto"

        last_error_message: str | None = None
        rejected_attempts: list[dict] = []        # next to last_error_message
        for attempt_number in range(max_retries + 1):
            response, latency_seconds = self._call_api(
                messages=turn.messages, tools=tool_schemas,
                tool_choice=tool_choice, reasoning_effort=effort,
            )
            turn.total_latency_seconds += latency_seconds
            turn.total_prompt_tokens += response.usage.prompt_tokens
            turn.total_completion_tokens += response.usage.completion_tokens
            message = response.choices[0].message

            if not message.tool_calls:
                if not require_tool_call:
                    return PlannerDecision(
                        tool_name=None,
                        raw_arguments={},
                        retries_used=attempt_number,
                        prompt_tokens=turn.total_prompt_tokens,
                        completion_tokens=turn.total_completion_tokens,
                        latency_seconds=turn.total_latency_seconds,
                        reasoning_effort=effort,
                        response_text=message.content if hasattr(message, "content") else None,
                        reasoning_text=_extract_reasoning_text(message),
                    )  # the model declined -- a valid outcome here
                last_error_message = "no tool call was made; you must call exactly one tool"
                self._append_plain_retry(turn, message, last_error_message)
                continue

            decision, last_error_message = self._validate_tool_calls(turn, message)
            if decision is None:
                rejected_attempts.append({
                    "attempt_number": attempt_number,
                    "error_message": last_error_message,
                    "arguments": [tool_call.function.arguments for tool_call in message.tool_calls],
                })
            if decision is not None:
                return PlannerDecision(
                    tool_name=decision[0], raw_arguments=decision[1],
                    retries_used=attempt_number,
                    prompt_tokens=turn.total_prompt_tokens,
                    completion_tokens=turn.total_completion_tokens,
                    latency_seconds=turn.total_latency_seconds,
                    reasoning_effort=effort,
                    response_text=message.content if hasattr(message, "content") else None,
                    reasoning_text=_extract_reasoning_text(message),
                )

        raise PlannerError(
            f"no valid tool call after {max_retries + 1} attempts",
            last_error_message=last_error_message,
            prompt_tokens=turn.total_prompt_tokens,
            completion_tokens=turn.total_completion_tokens,
            reasoning_text=_extract_reasoning_text(message),
            rejected_attempts=rejected_attempts,
        )

    def _validate_tool_calls(self, turn: _ConversationTurn,
                             message) -> tuple[tuple[str, dict] | None, str | None]:
        """Check the model's tool_calls against our own schemas. Returns
        (tool_name, raw_arguments) on success, or (None, error_message) after
        appending the correction turn to `turn.messages` for the next attempt."""
        if len(message.tool_calls) > 1:
            error_message = (
                f"you called {len(message.tool_calls)} tools in one response; "
                "call exactly one"
            )
            self._append_tool_call_retry(turn, message, error_message)
            return None, error_message

        tool_call = message.tool_calls[0]

        try:
            raw_arguments = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError as decode_error:
            error_message = f"arguments were not valid JSON: {decode_error}"
            self._append_tool_call_retry(turn, message, error_message)
            return None, error_message

        tool_spec = registry.get_tool_spec(tool_call.function.name)
        if tool_spec is None:
            error_message = f"unknown tool '{tool_call.function.name}'"
            self._append_tool_call_retry(turn, message, error_message)
            return None, error_message

        try:
            tool_spec.arguments_model.model_validate(raw_arguments)
        except ValidationError as validation_error:
            error_message = registry.format_validation_error(validation_error)
            self._append_tool_call_retry(turn, message, error_message)
            return None, error_message

        return (tool_call.function.name, raw_arguments), None

    def _append_tool_call_retry(self, turn: _ConversationTurn, message,
                                error_message: str) -> None:
        """Append the failed assistant turn plus a tool-role correction for
        every tool_call in it (the API requires a reply to each, even the
        ones we didn't inspect), so the next attempt is a valid conversation."""
        turn.messages.append({
            "role": "assistant",
            "content": message.content,
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in message.tool_calls
            ],
        })
        for tool_call in message.tool_calls:
            turn.messages.append({
                "role": "tool", "tool_call_id": tool_call.id,
                "content": f"rejected: {error_message}",
            })

    def _append_plain_retry(self, turn: _ConversationTurn, message,
                            instruction: str) -> None:
        turn.messages.append({"role": "assistant", "content": message.content or ""})
        turn.messages.append({"role": "user", "content": instruction})

    # ------------------------------------------------------------------ free text

    def write_plan(self, system_prompt: str, user_prompt: str,
                   reasoning_effort: str | None = None) -> PlannerText:
        """Free-text response, no tools. Used for the Plan step."""
        effort = reasoning_effort or self.default_reasoning_effort
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response, latency_seconds = self._call_api(
            messages=messages, tools=None, tool_choice=None, reasoning_effort=effort,
        )
        return PlannerText(
            text=response.choices[0].message.content or "",
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            latency_seconds=latency_seconds,
            reasoning_effort=effort,
            reasoning_text=_extract_reasoning_text(response.choices[0].message),
        )

    # ------------------------------------------------------------------ low-level call

    def _call_api(self, messages: list[dict], tools: list[dict] | None,
                  tool_choice: str | None, reasoning_effort: str):
        request_kwargs = {
            "model": self.model_name,
            "messages": messages,
            "extra_body": {"reasoning_effort": reasoning_effort},
        }
        if tools is not None:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = tool_choice
            request_kwargs["parallel_tool_calls"] = False  # confirmed accepted by the GLM API

        start_time = time.perf_counter()
        try:
            response = self._client.chat.completions.create(**request_kwargs)
        except (openai.APITimeoutError, openai.APIConnectionError) as api_error:
            raise PlannerError(
                f"planner API call failed: {type(api_error).__name__}: {api_error}"
            ) from api_error
        latency_seconds = time.perf_counter() - start_time
        return response, latency_seconds


# ------------------------------------------------------------------ reasoning extraction
def _extract_reasoning_text(message) -> str | None:
    """The model's reasoning text, if the API returned it. The openai client keeps
    fields it doesn't know as extras on the message object."""
    reasoning_text = getattr(message, "reasoning_content", None)
    if reasoning_text is None and getattr(message, "model_extra", None):
        reasoning_text = message.model_extra.get("reasoning_content")
    return reasoning_text or None