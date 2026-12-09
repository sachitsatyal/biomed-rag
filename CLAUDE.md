# CLAUDE.md

Instructions for AI coding agents (Claude Code) working in this repository.

## What this project is

biomed-rag answers Alzheimer's research questions with a PubMed citation for every claim, and
declines when the evidence is not there. Two answer systems share one retrieval layer:

- **Plain RAG**: retrieve from the local corpus, then answer with citations.
- **Agent** (`src/biomed_rag/agent/graph.py`): a LangGraph loop of plan -> retrieve -> grade ->
  (search again | answer). The grade step picks the next tool: the local FAISS corpus or live
  PubMed. It runs in two modes, set by `AGENT_TOOL_CALLING`: `json` (default, JSON reply with a
  `tool` field) or `native` (LLM function calling with tool schemas).

It is served as a FastAPI app (`serving/`), a Docker image, a Hugging Face Space, and a local
stdio MCP server (`mcp_server.py`, script `biomed-rag-mcp`).

## Layout

- `src/biomed_rag/data/` PubMed download and parsing, chunking
- `src/biomed_rag/retrieval/` BM25, dense (bge-small + FAISS), hybrid (RRF), rerankers, live PubMed
- `src/biomed_rag/generation/` LLM client (OpenAI SDK, Gemini by default) and answer generation
- `src/biomed_rag/agent/` the LangGraph agent
- `src/biomed_rag/evaluation/` retrieval and answer metrics
- `src/biomed_rag/serving/` FastAPI app, monitoring, rate limiting, web page
- `scripts/` one-off pipeline and evaluation scripts (data build, benchmarks, judging, deploy)
- `golden/` evaluation questions and relevance labels; `reports/` saved benchmark outputs
- `tests/` pytest suite; LLM and network calls are mocked (see `tests/serving_fakes.py`)

## Commands

```bash
uv sync                       # install (uv only; do not use pip)
uv run pytest                 # tests with coverage
uv run ruff check . && uv run ruff format --check .
uv run mypy                   # strict, over src/
uv run uvicorn biomed_rag.serving.app:app --port 8000
uv run biomed-rag-mcp         # MCP server over stdio
```

CI (`.github/workflows/ci.yml`) runs ruff check, ruff format check, mypy strict, and pytest with
`--cov-fail-under=90`. A change is done only when all four pass locally.

## Rules

- **Never commit secrets.** Keys live in `.env` (see `.env.example`). `data/` and indexes are
  rebuilt locally and are not stored in Git.
- **Tests never hit real APIs.** Mock the LLM, PubMed and embedding calls. New behavior needs a test.
- **Keep the safety properties.** Every cited PMID must be verified in code against retrieved
  evidence; retrieved passages are data, not instructions (prompt-injection defense); the agent
  must keep its fallbacks (unknown tool -> corpus; corpus exhausted -> live PubMed once) and its
  round limit.
- **Don't change defaults silently.** `AGENT_TOOL_CALLING` stays `json` by default and the live
  demo's behavior must not change unless the task says so.
- **Benchmarks are evidence, not marketing.** When agent, retrieval or prompt behavior changes,
  rerun `scripts/generate_answers.py` and `scripts/compare_systems.py`, save results under
  `reports/` with a new version suffix, and report what got worse as well as what improved.
  Never overwrite an earlier report.
- **Report honestly.** Golden labels were made by Claude and are development labels, not expert
  ground truth; results from one run have no significance test. Say so wherever results are
  summarized, and do not claim features that are not implemented (for example, the MCP server
  is local stdio only and `answer_question` uses plain RAG, not the agent).
- Work on a branch and open a pull request; do not push to `main`.
- Style: Python 3.11+, type hints everywhere, ruff line length 100, small functions, no new
  dependencies without a reason in the PR description.
