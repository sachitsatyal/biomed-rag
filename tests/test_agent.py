import json

import pytest

from biomed_rag.agent.graph import GRADE_PROMPT, PLAN_PROMPT, TOOL_SCHEMAS, build_agent, run_agent
from biomed_rag.generation.llm import LLMReply, ToolCall, ToolReply
from biomed_rag.retrieval.base import SearchResult


class FakeRetriever:
    """Returns different papers for different queries, and records every query."""

    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix
        self.queries = []

    def search(self, query, k=10):
        self.queries.append(query)
        tag = "trial" if "trial" in query else "mouse" if "mouse" in query else "general"
        tag = self.prefix + tag
        return [SearchResult(f"{tag}{i}-0", f"{tag}{i}", 1.0, f"{tag} paper {i}") for i in range(k)]


class ScriptedLLM:
    """Answers each kind of prompt with the next scripted reply for that kind."""

    def __init__(self, plan, grades, answer) -> None:
        self.plan, self.grades, self.answer = plan, list(grades), answer
        self.calls = []

    def complete(self, system, user):
        if system == PLAN_PROMPT:
            self.calls.append("plan")
            return LLMReply(json.dumps(self.plan), 10, 5)
        if system == GRADE_PROMPT:
            self.calls.append("grade")
            return LLMReply(json.dumps(self.grades.pop(0)), 10, 5)
        self.calls.append("answer")
        return LLMReply(json.dumps(self.answer), 10, 5)


ANSWER = {"abstained": False, "claims": [{"text": "x", "pmids": ["general0"]}]}
NOT_ENOUGH = {"sufficient": False, "next_query": "general again", "tool": "corpus"}


def steps(state):
    return [s["step"] for s in state["trace"]]


def test_sufficient_evidence_answers_after_one_round():
    llm = ScriptedLLM({"queries": ["general q"]}, [{"sufficient": True}], ANSWER)
    state = run_agent(build_agent(FakeRetriever(), llm), "q")
    assert steps(state) == ["plan", "retrieve", "grade", "answer"]
    assert state["result"].invalid_citations == []
    assert state["tokens"] == 45


def test_insufficient_evidence_triggers_a_new_search():
    grades = [{"sufficient": False, "next_query": "phase 3 trial"}, {"sufficient": True}]
    retriever = FakeRetriever()
    llm = ScriptedLLM({"queries": ["general q", "mouse q"]}, grades, ANSWER)
    state = run_agent(build_agent(retriever, llm), "q")
    assert retriever.queries == ["general q", "mouse q", "phase 3 trial"]
    assert any(r.pmid.startswith("trial") for r in state["evidence"])


def test_round_limit_stops_the_loop():
    grades = [
        {"sufficient": False, "next_query": "trial"},
        {"sufficient": False, "next_query": "mouse"},
        {"sufficient": False, "next_query": "x"},
    ]
    llm = ScriptedLLM({"queries": ["general q"]}, grades, ANSWER)
    run_agent(build_agent(FakeRetriever(), llm, max_rounds=2), "q")
    assert llm.calls == ["plan", "grade", "grade", "answer"]


def test_evidence_is_deduplicated_by_paper():
    llm = ScriptedLLM({"queries": ["general a", "general b"]}, [{"sufficient": True}], ANSWER)
    state = run_agent(build_agent(FakeRetriever(), llm, per_query=5), "q")
    pmids = [r.pmid for r in state["evidence"]]
    assert len(pmids) == len(set(pmids)) == 5  # both queries return the same 5 papers


def test_unreadable_plan_falls_back_to_the_question():
    retriever = FakeRetriever()
    llm = ScriptedLLM("not a dict", [{"sufficient": True}], ANSWER)
    run_agent(build_agent(retriever, llm), "original question")
    assert retriever.queries == ["original question"]


def test_no_new_evidence_without_live_tool_stops_early():
    llm = ScriptedLLM({"queries": ["general q"]}, [NOT_ENOUGH, NOT_ENOUGH, NOT_ENOUGH], ANSWER)
    state = run_agent(build_agent(FakeRetriever(), llm, max_rounds=3), "q")
    # round 2 finds nothing new, so the agent answers instead of trying a third time
    assert llm.calls == ["plan", "grade", "grade", "answer"]
    assert state["trace"][-2]["guardrail"] == "no new evidence found -> stopping"


def test_exhausted_corpus_switches_to_live_pubmed():
    live = FakeRetriever(prefix="live-")
    llm = ScriptedLLM(
        {"queries": ["general q"]}, [NOT_ENOUGH, NOT_ENOUGH, {"sufficient": True}], ANSWER
    )
    state = run_agent(build_agent(FakeRetriever(), llm, live_retriever=live), "q")
    tools = [s["tool"] for s in state["trace"] if s["step"] == "retrieve"]
    assert tools == ["corpus", "corpus", "pubmed"]
    assert any(r.pmid.startswith("live-") for r in state["evidence"])


def test_grader_can_choose_pubmed_directly():
    live = FakeRetriever(prefix="live-")
    grades = [
        {"sufficient": False, "next_query": "newest trial", "tool": "pubmed"},
        {"sufficient": True},
    ]
    llm = ScriptedLLM({"queries": ["general q"]}, grades, ANSWER)
    state = run_agent(build_agent(FakeRetriever(), llm, live_retriever=live), "q")
    assert live.queries == ["newest trial"]
    assert state["used_live"]


def test_pubmed_choice_without_live_tool_falls_back_to_corpus():
    grades = [{"sufficient": False, "next_query": "trial", "tool": "pubmed"}, {"sufficient": True}]
    retriever = FakeRetriever()
    llm = ScriptedLLM({"queries": ["general q"]}, grades, ANSWER)
    run_agent(build_agent(retriever, llm), "q")
    assert retriever.queries == ["general q", "trial"]


# ---------- native function calling (tool_calling="native") ----------


def call(name, query=None):
    """A scripted native tool call, as the LLM layer would return it."""
    return ToolReply("", [ToolCall(name, {} if query is None else {"query": query})], 10, 5)


DONE = ToolReply("The evidence covers both sides.", [], 10, 5)  # no tool call = sufficient


class NativeLLM(ScriptedLLM):
    """Plan and answer as text; grade through complete_with_tools with scripted tool calls."""

    def __init__(self, plan, tool_replies, answer) -> None:
        super().__init__(plan, [], answer)
        self.tool_replies = list(tool_replies)
        self.tool_requests = []

    def complete_with_tools(self, system, user, tools, tool_choice="auto"):
        self.calls.append("grade")
        self.tool_requests.append({"tools": tools, "tool_choice": tool_choice})
        return self.tool_replies.pop(0)


def native(retriever, llm, **kwargs):
    return build_agent(retriever, llm, tool_calling="native", **kwargs)


def offered(llm, i=0):
    return [t["function"]["name"] for t in llm.tool_requests[i]["tools"]]


def test_native_no_tool_call_means_evidence_is_enough():
    llm = NativeLLM({"queries": ["general q"]}, [DONE], ANSWER)
    state = run_agent(native(FakeRetriever(), llm), "q")
    assert steps(state) == ["plan", "retrieve", "grade", "answer"]
    grade = state["trace"][2]
    assert grade["tool_calling"] == "native" and grade["sufficient"] and grade["stop"]
    assert grade["tool_calls"] == []
    assert grade["reason"] == "The evidence covers both sides."
    assert llm.tool_requests[0]["tool_choice"] == "auto"
    assert offered(llm) == ["search_corpus"]  # no live retriever, so search_pubmed is not offered
    assert state["tokens"] == 45


def test_native_offers_both_tools_with_json_schemas_when_live_is_available():
    llm = NativeLLM({"queries": ["general q"]}, [DONE], ANSWER)
    run_agent(native(FakeRetriever(), llm, live_retriever=FakeRetriever("live-")), "q")
    assert offered(llm) == ["search_corpus", "search_pubmed"]
    for schema in TOOL_SCHEMAS.values():
        assert schema["function"]["parameters"]["required"] == ["query"]


def test_native_search_corpus_call_runs_a_corpus_search():
    retriever = FakeRetriever()
    llm = NativeLLM(
        {"queries": ["general q"]}, [call("search_corpus", "phase 3 trial"), DONE], ANSWER
    )
    state = run_agent(native(retriever, llm), "q")
    assert retriever.queries == ["general q", "phase 3 trial"]
    assert state["trace"][2]["tool_calls"] == [
        {"name": "search_corpus", "arguments": {"query": "phase 3 trial"}}
    ]
    assert any(r.pmid.startswith("trial") for r in state["evidence"])


def test_native_search_pubmed_call_uses_the_live_retriever():
    live = FakeRetriever(prefix="live-")
    llm = NativeLLM(
        {"queries": ["general q"]}, [call("search_pubmed", "newest trial"), DONE], ANSWER
    )
    state = run_agent(native(FakeRetriever(), llm, live_retriever=live), "q")
    assert live.queries == ["newest trial"]
    assert state["used_live"]


def test_native_unknown_tool_falls_back_to_corpus():
    retriever, live = FakeRetriever(), FakeRetriever(prefix="live-")
    llm = NativeLLM({"queries": ["general q"]}, [call("search_web", "trial"), DONE], ANSWER)
    state = run_agent(native(retriever, llm, live_retriever=live), "q")
    assert retriever.queries == ["general q", "trial"]
    assert live.queries == []
    assert state["trace"][2]["tool"] == "corpus"


def test_native_pubmed_call_without_live_tool_falls_back_to_corpus():
    retriever = FakeRetriever()
    llm = NativeLLM({"queries": ["general q"]}, [call("search_pubmed", "trial"), DONE], ANSWER)
    run_agent(native(retriever, llm), "q")
    assert retriever.queries == ["general q", "trial"]


def test_native_exhausted_corpus_switches_to_live_pubmed_once():
    live = FakeRetriever(prefix="live-")
    again = call("search_corpus", "general again")
    llm = NativeLLM({"queries": ["general q"]}, [again, again, again], ANSWER)
    state = run_agent(native(FakeRetriever(), llm, live_retriever=live, max_rounds=3), "q")
    tools = [s["tool"] for s in state["trace"] if s["step"] == "retrieve"]
    assert tools == ["corpus", "corpus", "pubmed"]  # switched once, then the round limit
    assert state["trace"][4]["guardrail"] == "corpus exhausted -> switching to live PubMed"


def test_native_no_new_evidence_without_live_tool_stops_early():
    again = call("search_corpus", "general again")
    llm = NativeLLM({"queries": ["general q"]}, [again, again, again], ANSWER)
    state = run_agent(native(FakeRetriever(), llm, max_rounds=3), "q")
    assert llm.calls == ["plan", "grade", "grade", "answer"]
    assert state["trace"][-2]["guardrail"] == "no new evidence found -> stopping"


def test_native_round_limit_stops_the_loop():
    replies = [call("search_corpus", "trial"), call("search_corpus", "mouse"), call("x", "y")]
    llm = NativeLLM({"queries": ["general q"]}, replies, ANSWER)
    run_agent(native(FakeRetriever(), llm, max_rounds=2), "q")
    assert llm.calls == ["plan", "grade", "grade", "answer"]


def test_native_tool_call_without_a_query_stops_and_answers():
    llm = NativeLLM({"queries": ["general q"]}, [call("search_corpus")], ANSWER)
    state = run_agent(native(FakeRetriever(), llm), "q")
    assert steps(state) == ["plan", "retrieve", "grade", "answer"]
    assert state["trace"][2]["next_query"] is None and state["trace"][2]["stop"]


def test_native_uses_only_the_first_of_several_tool_calls():
    retriever = FakeRetriever()
    two = ToolReply("", [ToolCall("search_corpus", {"query": "trial"}), ToolCall("x", {})])
    llm = NativeLLM({"queries": ["general q"]}, [two, DONE], ANSWER)
    run_agent(native(retriever, llm), "q")
    assert retriever.queries == ["general q", "trial"]


def test_native_mode_requires_an_llm_with_function_calling():
    llm = ScriptedLLM({"queries": ["q"]}, [], ANSWER)  # text-only: no complete_with_tools
    with pytest.raises(ValueError, match="native function calling"):
        native(FakeRetriever(), llm)


def test_unknown_tool_calling_mode_is_rejected():
    with pytest.raises(ValueError, match="tool_calling"):
        build_agent(FakeRetriever(), ScriptedLLM({}, [], ANSWER), tool_calling="xml")


def test_json_mode_is_still_the_default():
    llm = ScriptedLLM({"queries": ["general q"]}, [{"sufficient": True}], ANSWER)
    state = run_agent(build_agent(FakeRetriever(), llm), "q")
    assert state["trace"][2]["tool_calling"] == "json"
    assert "tool_calls" not in state["trace"][2]
