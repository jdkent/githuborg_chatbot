"""Hybrid retrieval layer combining vector and keyword search."""
from __future__ import annotations

from typing import Mapping, Sequence


class Retriever:
    """Retrieves candidate contexts from the vector store and graph."""

    def __init__(self, vector_store: "VectorStore", graph: "GraphBuilder" | None = None) -> None:
        self.vector_store = vector_store
        self.graph = graph

    def retrieve(
        self,
        prompt: str,
        filters: Mapping[str, object] | None = None,
        graph_depth: int = 0,
        top_k: int = 10,
    ) -> Sequence[Mapping[str, object]]:
        """Return contexts relevant to the prompt, optionally expanding via graph neighbors."""
        # For now, rely on vector search; keyword/hybrid and graph expansion can be added later.
        # Assume an embedding of the prompt is prepared by caller.
        raise NotImplementedError("Retriever requires an embedding of the prompt; integrate in QAService")
