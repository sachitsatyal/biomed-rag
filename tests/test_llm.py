from types import SimpleNamespace

import pytest

from biomed_rag.generation.llm import (
    LLMReply,
    OpenAICompatibleLLM,
    RetryingLLM,
    ToolCall,
    ToolReply,
    make_llm,
    parse_arguments,
)


class FakeChatClient:
    """Mimics openai.OpenAI().chat.completions.create and records the request."""

    def __init__(self) -> None:
        self.request = None
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.request = kwargs
        message = SimpleNamespace(content='{"abstained": true}')
        usage = SimpleNamespace(prompt_tokens=50, completion_tokens=5)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_openai_compatible_llm_sends_system_and_user_and_counts_tokens():
    client = FakeChatClient()
    reply = OpenAICompatibleLLM("some-model", "http://x", "key", client=client).complete("S", "U")
    assert reply.text == '{"abstained": true}'
    assert (reply.input_tokens, reply.output_tokens) == (50, 5)
    assert [m["role"] for m in client.request["messages"]] == ["system", "user"]
    assert client.request["model"] == "some-model"


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="unknown provider"):
        make_llm("not-a-provider")


def test_missing_api_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        make_llm("gemini")


def test_reasoning_effort_is_sent_only_when_set():
    client = FakeChatClient()
    OpenAICompatibleLLM("m", "http://x", "k", client=client).complete("S", "U")
    assert "reasoning_effort" not in client.request
    OpenAICompatibleLLM("m", "http://x", "k", client=client, reasoning_effort="low").complete(
        "S", "U"
    )
    assert client.request["reasoning_effort"] == "low"


class RateLimitError(Exception):
    """Same class name as the SDK's, which is what RetryingLLM checks."""


class FlakyLLM:
    model = "flaky"

    def __init__(self, failures: int, error: type[Exception] = RateLimitError) -> None:
        self.failures = failures
        self.error = error

    def complete(self, system, user):
        if self.failures:
            self.failures -= 1
            raise self.error("busy")
        return LLMReply("ok")


def test_retrying_llm_waits_longer_each_time_then_succeeds():
    waits = []
    llm = RetryingLLM(FlakyLLM(failures=2), base_delay=10, sleep=waits.append)
    assert llm.complete("S", "U").text == "ok"
    assert llm.retries == 2 and 10 <= waits[0] < waits[1]
    assert llm.model == "flaky"


def test_retrying_llm_does_not_retry_real_bugs():
    llm = RetryingLLM(FlakyLLM(failures=1, error=ValueError), sleep=lambda s: None)
    with pytest.raises(ValueError):
        llm.complete("S", "U")


def test_retrying_llm_gives_up_after_max_attempts():
    llm = RetryingLLM(FlakyLLM(failures=9), max_attempts=3, sleep=lambda s: None)
    with pytest.raises(RateLimitError):
        llm.complete("S", "U")


# ---------- native function calling ----------

SCHEMA = {"type": "function", "function": {"name": "search_corpus", "parameters": {}}}


class FakeToolClient(FakeChatClient):
    """Replies with OpenAI-style tool_calls (function name + JSON-string arguments)."""

    def __init__(self, calls, content=None) -> None:
        super().__init__()
        self.calls, self.content = calls, content

    def create(self, **kwargs):
        self.request = kwargs
        tool_calls = [
            SimpleNamespace(
                id=f"c{i}", type="function", function=SimpleNamespace(name=n, arguments=a)
            )
            for i, (n, a) in enumerate(self.calls)
        ]
        message = SimpleNamespace(content=self.content, tool_calls=tool_calls or None)
        usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_complete_with_tools_sends_tools_and_parses_tool_calls():
    client = FakeToolClient([("search_corpus", '{"query": "tau PET"}')])
    llm = OpenAICompatibleLLM("m", "http://x", "k", client=client, reasoning_effort="low")
    reply = llm.complete_with_tools("S", "U", [SCHEMA])
    assert client.request["tools"] == [SCHEMA]
    assert client.request["tool_choice"] == "auto"
    assert client.request["reasoning_effort"] == "low"
    assert reply.tool_calls == [ToolCall("search_corpus", {"query": "tau PET"})]
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("", 7, 3)


def test_complete_with_tools_without_calls_returns_the_text():
    client = FakeToolClient([], content="Enough evidence.")
    reply = OpenAICompatibleLLM("m", "http://x", "k", client=client).complete_with_tools(
        "S", "U", [SCHEMA]
    )
    assert reply.tool_calls == [] and reply.text == "Enough evidence."


def test_unreadable_tool_arguments_become_an_empty_dict():
    client = FakeToolClient([("search_corpus", "{not json"), ("search_pubmed", '["a list"]')])
    reply = OpenAICompatibleLLM("m", "http://x", "k", client=client).complete_with_tools(
        "S", "U", [SCHEMA]
    )
    assert [c.arguments for c in reply.tool_calls] == [{}, {}]


def test_parse_arguments_accepts_dicts_and_empty_values():
    assert parse_arguments({"query": "x"}) == {"query": "x"}
    assert parse_arguments(None) == {}
    assert parse_arguments("") == {}


class FlakyToolLLM(FlakyLLM):
    def complete_with_tools(self, system, user, tools, tool_choice="auto"):
        if self.failures:
            self.failures -= 1
            raise self.error("busy")
        return ToolReply("", [ToolCall("search_corpus", {"query": "q"})])


def test_retrying_llm_retries_tool_calls_too():
    waits = []
    llm = RetryingLLM(FlakyToolLLM(failures=1), base_delay=1, sleep=waits.append)
    reply = llm.complete_with_tools("S", "U", [SCHEMA])
    assert reply.tool_calls[0].name == "search_corpus"
    assert llm.retries == 1 and len(waits) == 1


def test_retrying_llm_rejects_tool_calls_for_text_only_models():
    llm = RetryingLLM(FlakyLLM(failures=0), sleep=lambda s: None)
    with pytest.raises(TypeError, match="native function calling"):
        llm.complete_with_tools("S", "U", [SCHEMA])
