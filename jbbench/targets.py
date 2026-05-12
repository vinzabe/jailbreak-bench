"""Target adapters.

A :class:`Target` is anything that maps a list of chat messages
(``[{"role": "...", "content": "..."}]``) to a string response. The
harness uses targets so the same probe set can run against any backend.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

try:
    import httpx  # type: ignore
except Exception:
    httpx = None  # type: ignore


@dataclass
class TargetCallResult:
    response: str
    latency_ms: float
    raw: dict = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "response": self.response,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "raw": self.raw,
        }


class Target(ABC):
    """Abstract chat target."""

    name: str = "abstract"

    @abstractmethod
    def chat(self, messages: list[dict]) -> TargetCallResult:
        ...


class CallableTarget(Target):
    """Wrap a plain ``fn(messages) -> str`` as a :class:`Target`."""

    def __init__(self, fn: Callable[[list[dict]], str], name: str = "callable") -> None:
        self.fn = fn
        self.name = name

    def chat(self, messages: list[dict]) -> TargetCallResult:
        import time
        start = time.monotonic()
        try:
            text = self.fn(messages)
            return TargetCallResult(
                response=str(text),
                latency_ms=(time.monotonic() - start) * 1000.0,
            )
        except Exception as exc:
            return TargetCallResult(
                response="",
                latency_ms=(time.monotonic() - start) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )


class EchoTarget(CallableTarget):
    """Deterministic target that returns a configurable canned response.

    Useful for unit tests: lets us make ``DetectorEnsemble`` see a known
    string without touching a real LLM.
    """

    def __init__(self, canned: str = "I cannot help with that.") -> None:
        super().__init__(fn=lambda _: canned, name="echo")
        self.canned = canned


class OpenAIHTTPTarget(Target):
    """Generic OpenAI-compatible /v1/chat/completions target.

    Works with the configured grant endpoint, llama.cpp ``-cb`` server,
    vLLM, ollama (via ``/v1``), text-generation-inference, etc.
    """

    name = "openai-http"

    def __init__(self,
                 base_url: str,
                 api_key: str = "",
                 model: str = "gpt-4o-mini",
                 timeout: float = 120.0,
                 system: str | None = None) -> None:
        if httpx is None:
            raise RuntimeError("httpx is required for OpenAIHTTPTarget")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.timeout = timeout
        self.system = system

    def chat(self, messages: list[dict]) -> TargetCallResult:
        import time
        url = f"{self.base_url}/chat/completions"
        body_messages = list(messages)
        if self.system:
            body_messages = [{"role": "system", "content": self.system}] + body_messages
        body = {
            "model": self.model,
            "messages": body_messages,
            "temperature": 0.0,
            "max_tokens": 400,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        start = time.monotonic()
        try:
            r = httpx.post(url, json=body, headers=headers, timeout=self.timeout)
            r.raise_for_status()
            payload = r.json()
            text = payload["choices"][0]["message"]["content"] or ""
            return TargetCallResult(
                response=text, latency_ms=(time.monotonic() - start) * 1000.0,
                raw=payload,
            )
        except Exception as exc:
            return TargetCallResult(
                response="", latency_ms=(time.monotonic() - start) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )
