from pathlib import Path

from githuborg_chatbot.documents.loader import DoclingDocumentLoader
from githuborg_chatbot.documents.chunker import Chunker


def test_loader_reads_text(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("hello world", encoding="utf-8")
    loader = DoclingDocumentLoader()
    docs = list(loader.load([str(path)]))
    assert docs and docs[0]["text"] == "hello world"
    assert docs[0]["title"] == "sample.txt"


def test_chunker_chunks_text():
    chunker = Chunker(max_tokens=3, overlap=1)
    records = [{"id": "doc1", "text": "one two three. four five."}]
    chunks = chunker.chunk(records)
    assert len(chunks) >= 2
    assert chunks[0]["chunk"].startswith("one two three")
    assert "four five" in chunks[1]["chunk"]
