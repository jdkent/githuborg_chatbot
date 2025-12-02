"""RAG pipeline for question answering and summarization."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Sequence

from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.vectorstore.base import VectorStore


@dataclass
class Answer:
    """LLM-generated answer with citations."""

    text: str
    citations: Sequence[Mapping[str, object]]
    related: Sequence[Mapping[str, object]] | None = None


class QAService:
    """Orchestrates retrieval and LLM synthesis for user queries."""

    def __init__(self, vector_store: VectorStore, embedder: EmbeddingService, llm_client: object) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.llm_client = llm_client

    def _sanitize_for_summary(self, contexts: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
        """Remove raw code and code paths; keep discussion-oriented artifacts."""
        sanitized = []
        for ctx in contexts:
            src_type = ctx.get("source_type") or ctx.get("type")
            if src_type == "code":
                continue  # drop code artifacts entirely
            new_ctx = dict(ctx)
            if src_type in {"issue", "issue_comment", "pr", "pr_review", "pr_comment", "discussion", "release"}:
                # keep text but can truncate if needed later
                sanitized.append(new_ctx)
                continue
            # default: keep non-code items
            sanitized.append(new_ctx)
        return sanitized

    def _build_prompt(self, question: str, contexts: Sequence[Mapping[str, object]]) -> list[dict]:
        context_texts = []
        for ctx in contexts:
            title = ctx.get("title") or ctx.get("path") or ctx.get("source")
            chunk = ctx.get("chunk") or ctx.get("text") or ""
            context_texts.append(f"- {title}: {chunk}")
        context_block = "\n".join(context_texts)
        system = (
            "You are a helpful assistant for a GitHub organization. "
            "Use the provided context to answer. Prefer the most recent and closed/merged status when relevant. "
            "Cite sources."
        )
        user = f"Question: {question}\nContext:\n{context_block}\nAnswer clearly with bullet points and cite IDs/links."
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def query(
        self,
        prompt: str,
        filters: Mapping[str, object] | None = None,
        graph_depth: int = 0,
        top_k: int = 10,
        recency_weight: float = 0.1,
    ) -> Answer:
        """Perform a query using RAG and return an answer with citations."""
        # Embed the prompt for vector search
        emb = self.embedder.embed([{"chunk": prompt}])[0]["embedding"]
        results = list(self.vector_store.query(query_vector=emb, filters=filters or {}, top_k=top_k))
        # Apply simple recency-aware re-ranking using updated_ts if present
        if results:
            max_ts = max(r.get("updated_ts", 0) or 0 for r in results) or 0
            for r in results:
                ts = r.get("updated_ts", 0) or 0
                rec_score = (ts / max_ts) if max_ts else 0
                r["adjusted_score"] = (r.get("score") or 0) + recency_weight * rec_score
            results.sort(key=lambda r: r.get("adjusted_score", r.get("score", 0)), reverse=True)
        messages = self._build_prompt(prompt, results)
        answer_text = self.llm_client.chat(messages)
        citations = []
        for r in results:
            citations.append(
                {
                    "id": r.get("id"),
                    "title": r.get("title") or r.get("path"),
                    "url": r.get("url"),
                    "score": r.get("score"),
                }
            )
        return Answer(text=answer_text, citations=citations, related=None)

    def _parse_iso_ts(self, value: str | None) -> float | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except Exception:
            return None

    def summarize_activity(
        self,
        org_name: str,
        since: str,
        until: str | None = None,
        use_all: bool = True,
        max_items: int | None = None,
    ) -> Answer:
        """Produce an activity digest for the given time window."""
        prompt = f"Summarize notable activity for org {org_name} since {since}" + (f" until {until}" if until else "")
        since_ts = self._parse_iso_ts(since)
        until_ts = self._parse_iso_ts(until) if until else None
        ts_filter: dict[str, object] = {}
        if since_ts is not None:
            ts_filter["gte"] = since_ts
        if until_ts is not None:
            ts_filter["lte"] = until_ts
        filters = {"org": org_name}
        if ts_filter:
            filters["updated_ts"] = ts_filter
        if use_all:
            contexts = list(self.vector_store.list_artifacts(filters=filters, limit=max_items))
            contexts.sort(key=lambda r: r.get("updated_ts") or 0, reverse=True)
            if max_items:
                contexts = contexts[:max_items]
            contexts = self._sanitize_for_summary(contexts)
            messages = self._build_prompt(prompt, contexts)
            answer_text = self.llm_client.chat(messages)
            citations = [
                {
                    "id": r.get("id"),
                    "title": r.get("title") or r.get("path"),
                    "url": r.get("url"),
                    "score": r.get("score"),
                }
                for r in contexts
            ]
            return Answer(text=answer_text, citations=citations, related=None)
        return self.query(prompt, filters=filters)
