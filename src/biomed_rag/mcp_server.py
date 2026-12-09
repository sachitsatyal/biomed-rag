"""MCP server: use biomed-rag's search and cited answers from any MCP client.

Exposes three tools over the Model Context Protocol (official `mcp` Python SDK):
- search_corpus:   search the local Alzheimer's corpus (dense FAISS index)
- search_pubmed:   search live PubMed (needs NCBI_API_KEY)
- answer_question: a cited answer whose PMIDs are verified against the retrieved evidence

Run (stdio transport, as Claude Desktop / Claude Code launch it):  uv run biomed-rag-mcp
The model and index load on the first tool call, so the server starts instantly.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Generic, Literal, Protocol, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from biomed_rag.generation.answer import GeneratedAnswer
from biomed_rag.retrieval.base import Retriever, SearchResult

T = TypeVar("T")
MAX_K = 20

INSTRUCTIONS = """Tools for Alzheimer's disease research literature (PubMed abstracts).
Use search_corpus first (fast, ~2,000 curated abstracts, 2015-2026); use search_pubmed for
topics missing from the corpus or for the newest studies. answer_question returns an answer
where every PMID has been checked against the retrieved papers, or abstains.
Research prototype: not medical advice."""


class Answerer(Protocol):
    """Anything that answers a question with cited evidence (e.g. AnswerGenerator)."""

    def answer(self, question: str) -> GeneratedAnswer: ...


@dataclass
class McpComponents:
    corpus: Retriever
    answerer: Answerer
    live: Retriever | None = None


class Paper(BaseModel):
    pmid: str
    title: str
    abstract: str
    url: str
    source: Literal["corpus", "pubmed"]
    score: float


class Citation(BaseModel):
    pmid: str
    title: str
    url: str


class VerifiedClaim(BaseModel):
    text: str
    pmids: list[str]


class VerifiedAnswer(BaseModel):
    question: str
    abstained: bool
    abstain_reason: str | None
    claims: list[VerifiedClaim]  # every PMID here was in the retrieved evidence
    citations: list[Citation]
    removed_citations: list[str]  # PMIDs the model cited that were NOT in the evidence
    dropped_claims: int  # claims left with no verified citation, so not returned


class Lazy(Generic[T]):
    """Build an expensive object on first use, once, even with concurrent tool calls."""

    def __init__(self, load: Callable[[], T]) -> None:
        self._load = load
        self._value: T | None = None
        self._lock = threading.Lock()

    def get(self) -> T:
        with self._lock:
            if self._value is None:
                with quiet_stdout():
                    self._value = self._load()
            return self._value


@contextlib.contextmanager
def quiet_stdout() -> Iterator[None]:
    """stdio MCP uses stdout for protocol messages, so any print() must go to stderr."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _url(pmid: str) -> str:
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def _paper(result: SearchResult, source: Literal["corpus", "pubmed"]) -> Paper:
    title, _, abstract = result.text.partition("\n")
    return Paper(
        pmid=result.pmid,
        title=title.strip(),
        abstract=abstract.strip(),
        url=_url(result.pmid),
        source=source,
        score=round(float(result.score), 4),
    )


def _check_query(query: str, k: int) -> int:
    if not query.strip():
        raise ToolError("query must not be empty")
    if len(query) > 300:
        raise ToolError("query is too long (max 300 characters)")
    return max(1, min(k, MAX_K))


def verified_answer(result: GeneratedAnswer) -> VerifiedAnswer:
    """Keep only citations found in the evidence; drop claims left with no citation."""
    allowed = {r.pmid: r for r in result.evidence}
    claims: list[VerifiedClaim] = []
    removed: set[str] = set()
    dropped = 0
    for claim in result.answer.claims:
        good = [p for p in claim.pmids if p in allowed]
        removed.update(p for p in claim.pmids if p not in allowed)
        if good:
            claims.append(VerifiedClaim(text=claim.text, pmids=good))
        else:
            dropped += 1
    cited = dict.fromkeys(p for c in claims for p in c.pmids)  # ordered, unique
    citations = [
        Citation(pmid=p, title=allowed[p].text.partition("\n")[0].strip(), url=_url(p))
        for p in cited
    ]
    return VerifiedAnswer(
        question=result.question,
        abstained=result.answer.abstained,
        abstain_reason=result.answer.abstain_reason,
        claims=claims,
        citations=citations,
        removed_citations=sorted(removed),
        dropped_claims=dropped,
    )


def build_server(load: Callable[[], McpComponents]) -> MCPServer:
    """Create the MCP server. `load` builds the pipeline; tests pass fakes."""
    components = Lazy(load)
    server = MCPServer("biomed-rag", instructions=INSTRUCTIONS)

    @server.tool()
    def search_corpus(query: str, k: int = 5) -> list[Paper]:
        """Search the local corpus of ~2,000 Alzheimer's disease PubMed abstracts (2015-2026).

        Returns up to k papers (max 20), best first, with PMID, title, abstract and link.
        """
        k = _check_query(query, k)
        with quiet_stdout():
            results = components.get().corpus.search(query, k=k)
        return [_paper(r, "corpus") for r in results]

    @server.tool()
    def search_pubmed(query: str, k: int = 5) -> list[Paper]:
        """Search live PubMed for papers with abstracts (slower; for topics or recent studies
        missing from the local corpus). Returns up to k papers (max 20) with PMID and link.
        """
        k = _check_query(query, k)
        live = components.get().live
        if live is None:
            raise ToolError("live PubMed search is disabled: set NCBI_API_KEY in .env")
        with quiet_stdout():
            results = live.search(query, k=k)
        return [_paper(r, "pubmed") for r in results]

    @server.tool()
    def answer_question(question: str) -> VerifiedAnswer:
        """Answer an Alzheimer's research question from the local corpus.

        Every claim cites PMIDs that were checked against the retrieved papers (unverified
        citations are removed). Abstains when the evidence does not answer the question.
        Research prototype, not medical advice.
        """
        if not 5 <= len(question.strip()) <= 500:
            raise ToolError("question must be 5-500 characters")
        with quiet_stdout():
            result = components.get().answerer.answer(question)
        return verified_answer(result)

    return server


def load_components() -> McpComponents:  # pragma: no cover - needs the index, model and keys
    """Build the real pipeline from .env settings (same variables as the web API)."""
    from dotenv import load_dotenv

    load_dotenv()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from biomed_rag.data.pubmed import PubMedClient
    from biomed_rag.generation.answer import AnswerGenerator
    from biomed_rag.generation.llm import RetryingLLM, make_llm
    from biomed_rag.retrieval.dense import DenseRetriever
    from biomed_rag.retrieval.pubmed_live import PubMedLiveRetriever

    llm = RetryingLLM(
        make_llm(
            os.environ.get("LLM_PROVIDER", "gemini"),
            os.environ.get("LLM_MODEL", "gemini-3.1-flash-lite"),
            os.environ.get("LLM_REASONING_EFFORT", "low"),
        )
    )
    corpus = DenseRetriever.load(
        os.environ.get("DENSE_INDEX", "data/indexes/dense_bge-small_abstract")
    )
    live = None
    if os.environ.get("NCBI_API_KEY"):
        client = PubMedClient(os.environ["NCBI_API_KEY"], os.environ.get("NCBI_EMAIL", ""))
        live = PubMedLiveRetriever(client)
    return McpComponents(corpus=corpus, answerer=AnswerGenerator(corpus, llm), live=live)


def main() -> None:  # pragma: no cover - blocks, serving stdio
    build_server(load_components).run("stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
