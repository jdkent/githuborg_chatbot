# Development Plan

## Stage 1: Foundation and Environment
- Document env vars in `.env.example` (GITHUB_TOKEN, GITHUB_ORG, GITHUB_API_URL, QDRANT_HOST/PORT, EMBEDDING_PROVIDER/MODEL).
- Add minimal settings loader and wiring for Qdrant and embedding provider config.
- Add docker-compose docs and quickstart: `docker compose up -d qdrant`.
- Tests: none; just validate settings loader with a small unit test.

## Stage 2: GitHub Ingestion (Read-Only)
- Implement `GitHubSourceAdapter` for repos, issues, PRs (with reviews/comments), discussions, projects/milestones, wikis.
- Add pagination, rate-limit backoff, and since/etag caching.
- Normalize records into a common schema with status and timestamps.
- Tests: pytest-recording cassettes for each API fetch; unit tests for normalization; rate-limit/backoff logic tests.

## Stage 3: Document Pipeline
- Wire Docling loader for files/URLs; add link-follow toggle.
- Implement chunker for code and prose with provenance metadata.
- Add unit tests for parsing/chunking.
- Tests: unit tests for loaders and chunking, including link-follow toggle.

## Stage 4: Embeddings and Vector Store
- Implement `EmbeddingService` for sentence-transformers (local) with optional hosted adapters.
- Implement `QdrantStore` and abstraction wiring; add hybrid text filter support.
- Add embedded Qdrant fixture (location=":memory:") for tests.
- Tests: embedding unit tests (mock/fixture models), vector store integration tests against embedded Qdrant, filter coverage.

## Stage 5: Graph Extraction
- Implement `GraphBuilder` to detect references (issue↔PR↔discussion) from text/links.
- Persist `LinkEdge` metadata alongside embeddings.
- Add tests with fixtures covering link extraction.
- Tests: unit tests for link extraction; integration test writing edges to store.

## Stage 6: Retrieval and QA
- Implement `Retriever` (vector + optional keyword) with metadata filters and graph expansion.
- Implement `QAService` RAG flow and activity summaries (since/until).
- Add prompt templates for prioritization/recency bias.
- Tests: retrieval integration tests (embedded Qdrant); QAService tests with stub LLM; activity summary with since/until filters.

## Stage 7: CLI and Service Layer
- Finish Typer commands for ingest org/docs, query, and activity summary.
- Optional FastAPI service with health and query endpoints.
- Add logging/metrics hooks (counts, latency, staleness).
- Tests: CLI smoke tests (Typer runner); optional API tests if FastAPI added.

## Stage 8: Webhooks/Incremental Updates
- Implement `WebhookHandler` to refresh on issue/PR/discussion/comment/commit events.
- Add polling fallback for environments without webhooks.
- Tests: unit tests on webhook payload routing; integration test to ensure refresh triggers upserts.

## Stage 9: Testing and Fixtures
- Add pytest + pytest-recording cassettes for GitHub API flows (smoke ingest, query).
- Add integration test: ingest small repo snapshot -> retrieve -> QA answer with citations.
- Add performance sanity test for batch ingest.
- Tests: expand cassette coverage; end-to-end smoke; performance sanity (time-bound).

## Stage 10: Hardening and DX
- Add linting (ruff), type checks, and pre-commit config.
- Add Makefile/scripts for common tasks (fmt, test, ingest sample).
- Improve docs (README, runbook notes) and example queries.
- Tests: enforce lint/type checks in CI; keep smoke tests green.

## MVP Completion Checklist (current gaps)
- [ ] Ingest code blob contents (not just paths) and chunk/embed code.
- [ ] Numeric `updated_ts` filters for since/until (recency) across queries.
- [ ] Implement `refresh_from_webhook` / incremental re-sync stub for events.
- [ ] Explicit milestone/project link edges (partially added; ensure stored).
