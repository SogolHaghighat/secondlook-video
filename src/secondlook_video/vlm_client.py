"""HTTP client for the Molmo2 server (OpenAI-compatible, custom video_frames part)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx

from .config import Settings


class VLMError(RuntimeError):
    """Server refused or failed. The message is the server's own text when available."""


@dataclass
class VLMResult:
    text: str
    finish_reason: str              # "stop" or "length"
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float          # client-side, includes network
    server_metadata: dict = field(default_factory=dict)  # the server's `secondlook` block

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class VLMClient:
    def __init__(self, base_url: str, model_name: str, max_output_tokens: int,
                 timeout_seconds: float,
                 test_transport: httpx.BaseTransport | None = None):
        self.model_name = model_name
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        # server root (without /v1), used for the health check
        self._server_root_url = base_url.rstrip("/").removesuffix("/v1")
        # `test_transport` is only for tests (httpx.MockTransport)
        self._http_client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            transport=test_transport,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> "VLMClient":
        return cls(
            base_url=settings.molmo_url,
            model_name=settings.molmo_model,
            max_output_tokens=settings.vlm_max_tokens,
            timeout_seconds=settings.vlm_timeout_seconds,
        )

    def ask(self, video_frames_part: dict, question: str,
            max_output_tokens: int | None = None) -> VLMResult:
        """One VLM call. `video_frames_part` comes from FrameIndex.video_frames_part()."""
        request_payload = {
            "model": self.model_name,
            "messages": [{
                "role": "user",
                "content": [video_frames_part, {"type": "text", "text": question}],
            }],
            "max_tokens": max_output_tokens or self.max_output_tokens,
            "temperature": 0,  # greedy, same as the baseline
        }

        start_time = time.perf_counter()
        try:
            http_response = self._http_client.post("/chat/completions", json=request_payload)
        except httpx.TimeoutException as timeout_error:
            raise VLMError(
                f"the Molmo2 server did not answer within {self.timeout_seconds:.0f}s "
                f"(it may still be working on the request): {timeout_error}"
            ) from timeout_error
        except httpx.HTTPError as connection_error:
            raise VLMError(f"cannot reach the Molmo2 server: {connection_error}") from connection_error
        latency_seconds = time.perf_counter() - start_time

        if http_response.status_code != 200:
            # the server explains over-limit requests; pass that through
            raise VLMError(
                f"server returned {http_response.status_code}: {http_response.text[:500]}"
            )

        response_body = http_response.json()
        first_choice = response_body["choices"][0]
        token_usage = response_body.get("usage", {})
        return VLMResult(
            text=first_choice["message"]["content"],
            finish_reason=first_choice.get("finish_reason", "stop"),
            prompt_tokens=token_usage.get("prompt_tokens", 0),
            completion_tokens=token_usage.get("completion_tokens", 0),
            latency_seconds=latency_seconds,
            server_metadata=response_body.get("secondlook", {}),
        )

    def health(self) -> dict | None:
        """The server's /health answer (model, revision, limits), or None if it is not reachable."""
        try:
            health_response = httpx.get(f"{self._server_root_url}/health", timeout=5.0)
        except httpx.HTTPError:
            return None
        if health_response.status_code != 200:
            return None
        return health_response.json()

    def is_healthy(self) -> bool:
        return self.health() is not None

    def close(self) -> None:
        self._http_client.close()