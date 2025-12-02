"""Chunking strategies for code and prose artifacts."""
from __future__ import annotations

import re
from typing import Iterable, Mapping, Sequence


class Chunker:
    """Splits content into embedding-ready chunks with provenance metadata."""

    def __init__(self, max_tokens: int = 512, overlap: int = 50) -> None:
        self.max_tokens = max_tokens
        self.overlap = overlap

    def _split_sentences(self, text: str) -> list[str]:
        # Simple sentence splitter; can be replaced with NLP if needed.
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

    def _split_code_blocks(self, text: str) -> list[str]:
        """Naive code split on function/class boundaries."""
        parts = re.split(r"(?=^def |^class )", text, flags=re.MULTILINE)
        return [p.strip() for p in parts if p.strip()]

    def _merge_to_chunks(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        for piece in pieces:
            words = piece.split()
            if not words:
                continue
            if current_len + len(words) > self.max_tokens and current:
                chunks.append(" ".join(current))
                # start next chunk with overlap from previous
                if self.overlap and len(current) > self.overlap:
                    current = current[-self.overlap :]
                    current_len = len(current)
                else:
                    current = []
                    current_len = 0
            current.extend(words)
            current_len += len(words)
        if current:
            chunks.append(" ".join(current))
        return chunks

    def chunk(self, records: Iterable[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
        """Chunk parsed documents or code snapshots while preserving provenance."""
        output: list[Mapping[str, object]] = []
        for rec in records:
            text = rec.get("text", "") or ""
            if rec.get("type") == "code":
                pieces = self._split_code_blocks(text)
            else:
                pieces = self._split_sentences(text)
            merged = self._merge_to_chunks(pieces if pieces else [text])
            for idx, chunk in enumerate(merged):
                new_rec = dict(rec)
                new_rec["chunk"] = chunk
                new_rec["chunk_id"] = f"{rec.get('id', '')}::chunk{idx}"
                output.append(new_rec)
        return output
