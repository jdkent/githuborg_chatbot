"""Docling-backed document loader for files and URLs."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

from docling.document_converter import DocumentConverter


class DoclingDocumentLoader:
    """Loads external documents/URLs and yields parsed records ready for chunking."""

    def __init__(self, follow_links: bool = False) -> None:
        self.follow_links = follow_links
        self._converter = DocumentConverter()

    def load(self, inputs: Iterable[str]) -> Iterable[Mapping[str, object]]:
        """Parse documents via Docling and emit structured representations."""
        for inp in inputs:
            path = Path(inp)
            try:
                result = self._converter.convert(Path(path))
                text = result.document.export_to_markdown()
            except Exception:
                text = path.read_text(encoding="utf-8")
            yield {
                "id": str(path),
                "title": path.name,
                "text": text,
                "source": str(path),
                "follow_links": self.follow_links,
            }
