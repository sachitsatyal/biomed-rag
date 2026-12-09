"""A thin, swappable interface to large language models."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

T = TypeVar("T")


@dataclass
class LLMReply:
    """The model's text plus token counts, so every call's cost can be tracked."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    """Anything that turns a system prompt and a user message into a reply."""

    def complete(self, system: str, user: str) -> LLMReply: ...


@dataclass
class ToolCall:
    """One function call requested by the model: which tool, with which arguments."""

    name: str
    arguments: dict[str, Any]


@dataclass
class ToolReply:
    """A reply that may contain native tool calls instead of (or as well as) text."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class ToolCallingLLM(LLM, Protocol):
    """An LLM that also supports native function calling (`tools=` / `tool_calls`)."""

    def complete_with_tools(
        self, system: str, user: str, tools: list[dict[str, Any]], tool_choice: str = "auto"
    ) -> ToolReply: ...


def parse_arguments(raw: Any) -> dict[str, Any]:
    """Tool-call arguments arrive as a JSON string; anything unreadable becomes {}."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


# Many providers speak the same "OpenAI-compatible" API; only the address and key differ.
PROVIDERS: dict[str, dict[str, str | None]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-3.8-flash",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "key_env": None,
        "model": "qwen2.5:7b",
    },
}


class OpenAICompatibleLLM:
    """Any OpenAI-compatible chat API: Gemini, Ollama, Groq, OpenAI and others."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        client: Any = None,
        reasoning_effort: str | None = None,
        timeout: float = 90.0,
    ) -> None:
        if client is None:
            from openai import OpenAI  # imported here so tests never need the SDK

            # Fail fast: a hung request errors after `timeout` seconds instead of ten minutes.
            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort

    def _create(self, system: str, user: str, **kwargs: Any) -> Any:
        extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        return self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **extra,
            **kwargs,
        )

    def complete(self, system: str, user: str) -> LLMReply:
        response = self._create(system, user)
        input_tokens, output_tokens = _usage(response)
        return LLMReply(response.choices[0].message.content or "", input_tokens, output_tokens)

    def complete_with_tools(
        self, system: str, user: str, tools: list[dict[str, Any]], tool_choice: str = "auto"
    ) -> ToolReply:
        """Native function calling: the model answers with `tool_calls` or with plain text."""
        response = self._create(system, user, tools=tools, tool_choice=tool_choice)
        message = response.choices[0].message
        calls = []
        for call in getattr(message, "tool_calls", None) or []:
            function = getattr(call, "function", None)
            if function is not None and getattr(function, "name", None):
                calls.append(ToolCall(function.name, parse_arguments(function.arguments)))
        input_tokens, output_tokens = _usage(response)
        return ToolReply(message.content or "", calls, input_tokens, output_tokens)


def _usage(response: Any) -> tuple[int, int]:
    usage = response.usage
    return (
        getattr(usage, "prompt_tokens", 0) or 0,
        getattr(usage, "completion_tokens", 0) or 0,
    )


class AnthropicLLM:
    """Claude via the Anthropic API. Reads ANTHROPIC_API_KEY from the environment.

    Text-only here: native function calling is implemented for OpenAI-compatible APIs.
    """

    def __init__(self, model: str = "claude-sonnet-5-5", max_tokens: int = 4000) -> None:
        from anthropic import Anthropic

        self.client = Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> LLMReply:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMReply(text, response.usage.input_tokens, response.usage.output_tokens)


def make_llm(provider: str, model: str | None = None, reasoning_effort: str | None = None) -> LLM:
    """Build an LLM by provider name, e.g. make_llm("gemini") or make_llm("ollama")."""
    if provider == "anthropic":
        return AnthropicLLM(model or "claude-sonnet-5-5")
    if provider not in PROVIDERS:
        known = ", ".join([*PROVIDERS, "anthropic"])
        raise ValueError(f"unknown provider {provider!r}; choose one of: {known}")
    preset = PROVIDERS[provider]
    key_env = preset["key_env"]
    api_key = os.environ.get(key_env, "") if key_env else "not-needed"
    if not api_key:
        raise ValueError(f"set {key_env} in your .env file")
    return OpenAICompatibleLLM(
        model or str(preset["model"]),
        str(preset["base_url"]),
        api_key,
        reasoning_effort=reasoning_effort,
    )


RETRYABLE_ERRORS = {
    "RateLimitError",  # 429: too many requests
    "InternalServerError",  # 5xx, e.g. 503 overloaded
    "APITimeoutError",
    "APIConnectionError",
}


class RetryingLLM:
    """Wrap any LLM: on temporary errors, wait (exponential backoff + jitter) and try again."""

    def __init__(
        self,
        llm: LLM,
        max_attempts: int = 4,
        base_delay: float = 10.0,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        import time

        self.llm = llm
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.sleep = sleep or time.sleep
        self.retries = 0

    @property
    def model(self) -> str:
        return str(getattr(self.llm, "model", ""))

    def _with_retries(self, call: Callable[[], T]) -> T:
        import random

        for attempt in range(1, self.max_attempts + 1):
            try:
                return call()
            except Exception as error:
                if type(error).__name__ not in RETRYABLE_ERRORS or attempt == self.max_attempts:
                    raise
                self.retries += 1
                self.sleep(self.base_delay * 2 ** (attempt - 1) * (1 + 0.25 * random.random()))
        raise RuntimeError("unreachable")

    def complete(self, system: str, user: str) -> LLMReply:
        return self._with_retries(lambda: self.llm.complete(system, user))

    def complete_with_tools(
        self, system: str, user: str, tools: list[dict[str, Any]], tool_choice: str = "auto"
    ) -> ToolReply:
        inner: Callable[..., ToolReply] | None = getattr(self.llm, "complete_with_tools", None)
        if inner is None:
            raise TypeError(f"{type(self.llm).__name__} does not support native function calling")
        return self._with_retries(lambda: inner(system, user, tools, tool_choice))
