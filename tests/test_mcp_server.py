import asyncio

from mcp import Client

from biomed_rag.generation.answer import CitedAnswer, Claim, GeneratedAnswer
from biomed_rag.mcp_server import McpComponents, build_server, verified_answer
from biomed_rag.retrieval.base import SearchResult


class FakeRetriever:
    def __init__(self, prefix: str, noisy: bool = False) -> None:
        self.prefix, self.noisy, self.calls = prefix, noisy, []

    def search(self, query, k=10):
        self.calls.append((query, k))
        if self.noisy:
            print("fetched 1/1")  # like PubMedClient.fetch: must not reach stdout
        return [
            SearchResult(
                f"{self.prefix}{i}-0", f"{self.prefix}{i}", 1.0 / (i + 1), f"Title {i}\n\nAbs {i}"
            )
            for i in range(k)
        ]


EVIDENCE = [SearchResult("111-0", "111", 0.9, "Lecanemab trial\n\nAbstract.")]


class FakeAnswerer:
    def answer(self, question):
        answer = CitedAnswer(
            abstained=False,
            claims=[
                Claim(text="Slowed decline.", pmids=["111", "999"]),  # 999 is not in evidence
                Claim(text="Made up.", pmids=["888"]),  # no verified citation left
            ],
        )
        return GeneratedAnswer(question, answer, EVIDENCE, invalid_citations=["888", "999"])


def components(live=True, noisy=False):
    loads = []

    def load():
        loads.append(1)
        return McpComponents(
            corpus=FakeRetriever("c"),
            answerer=FakeAnswerer(),
            live=FakeRetriever("p", noisy=noisy) if live else None,
        )

    return load, loads


def run(coro_fn, server):
    async def main():
        async with Client(server) as client:
            return await coro_fn(client)

    return asyncio.run(main())


def test_server_lists_its_three_tools_with_schemas():
    load, loads = components()
    result = run(lambda c: c.list_tools(), build_server(load))
    tools = {t.name: t for t in result.tools}
    assert sorted(tools) == ["answer_question", "search_corpus", "search_pubmed"]
    assert tools["search_corpus"].input_schema["required"] == ["query"]
    assert tools["answer_question"].input_schema["required"] == ["question"]
    assert loads == []  # listing tools does not load the model or index


def test_search_corpus_returns_papers_and_clamps_k():
    load, loads = components()
    result = run(
        lambda c: c.call_tool("search_corpus", {"query": "tau", "k": 50}), build_server(load)
    )
    papers = result.structured_content["result"]
    assert not result.is_error
    assert len(papers) == 20  # k is capped at 20
    assert papers[0] == {
        "pmid": "c0",
        "title": "Title 0",
        "abstract": "Abs 0",
        "url": "https://pubmed.ncbi.nlm.nih.gov/c0/",
        "source": "corpus",
        "score": 1.0,
    }


def test_components_load_once_across_calls():
    load, loads = components()
    server = build_server(load)

    async def two_calls(c):
        await c.call_tool("search_corpus", {"query": "a"})
        await c.call_tool("search_corpus", {"query": "b"})

    run(two_calls, server)
    assert loads == [1]


def test_search_pubmed_uses_live_retriever_and_keeps_stdout_clean(capsys):
    load, _ = components(noisy=True)
    result = run(
        lambda c: c.call_tool("search_pubmed", {"query": "tau", "k": 2}), build_server(load)
    )
    assert [p["source"] for p in result.structured_content["result"]] == ["pubmed", "pubmed"]
    captured = capsys.readouterr()
    assert "fetched" not in captured.out and "fetched" in captured.err


def test_search_pubmed_disabled_returns_a_tool_error():
    load, _ = components(live=False)
    result = run(lambda c: c.call_tool("search_pubmed", {"query": "tau"}), build_server(load))
    assert result.is_error
    assert "NCBI_API_KEY" in result.content[0].text


def test_empty_or_too_long_queries_are_rejected():
    load, _ = components()
    server = build_server(load)
    assert run(lambda c: c.call_tool("search_corpus", {"query": "  "}), server).is_error
    assert run(lambda c: c.call_tool("search_corpus", {"query": "x" * 301}), server).is_error
    assert run(lambda c: c.call_tool("answer_question", {"question": "hi"}), server).is_error


def test_answer_question_returns_only_verified_citations():
    load, _ = components()
    args = {"question": "Does lecanemab slow decline?"}
    result = run(lambda c: c.call_tool("answer_question", args), build_server(load))
    answer = result.structured_content
    assert answer["claims"] == [{"text": "Slowed decline.", "pmids": ["111"]}]
    assert answer["citations"] == [
        {"pmid": "111", "title": "Lecanemab trial", "url": "https://pubmed.ncbi.nlm.nih.gov/111/"}
    ]
    assert answer["removed_citations"] == ["888", "999"]
    assert answer["dropped_claims"] == 1


def test_verified_answer_keeps_abstentions():
    abstained = GeneratedAnswer(
        "q", CitedAnswer(abstained=True, abstain_reason="no evidence"), EVIDENCE
    )
    out = verified_answer(abstained)
    assert out.abstained and out.abstain_reason == "no evidence"
    assert out.claims == [] and out.citations == []
