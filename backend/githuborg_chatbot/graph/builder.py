"""Builds relationship graphs between artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping
import re


@dataclass
class GraphSummary:
    """Summary of graph extraction work."""

    edges_created: int = 0
    nodes_touched: int = 0
    notes: str | None = None


class GraphBuilder:
    """Extracts links (issue<->PR<->discussion) and persists them."""

    def __init__(self, vector_store: "VectorStore") -> None:
        self.vector_store = vector_store

    def build(self, artifacts: Iterable[Mapping[str, object]]) -> GraphSummary:
        """Derive graph edges from artifact references and store them."""
        edges = 0
        nodes = 0
        pattern = re.compile(r"(#\d+|https?://[\\w./-]+)", re.IGNORECASE)
        upserts = []
        for art in artifacts:
            nodes += 1
            body = art.get("text") or ""
            matches = pattern.findall(body)
            # Milestone/project links
            milestone = art.get("milestone")
            if milestone:
                matches.append(f"milestone:{milestone}")
            if art.get("source_type") in {"project"}:
                matches.append("artifact:project")
            if not matches:
                continue
            for idx, m in enumerate(matches):
                upserts.append(
                    {
                        "id": f"edge-{art.get('id')}-{idx}",
                        "source_type": art.get("source_type"),
                        "source_id": art.get("source_id"),
                        "relation": "refers_to",
                        "target": m,
                        "embedding": art.get("embedding", [0.0]),
                    }
                )
                edges += 1
        if upserts:
            self.vector_store.upsert(upserts)
        return GraphSummary(edges_created=edges, nodes_touched=nodes, notes=None)
