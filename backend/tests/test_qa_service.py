import pytest

from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.query.qa import QAService
from githuborg_chatbot.vectorstore.qdrant import QdrantStore
from qdrant_client.local.qdrant_local import QdrantLocal


class DummyLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return "Answer"


def make_store(tmp_path):
    client = QdrantLocal(location=":memory:")
    return QdrantStore(client=client, collection="test")


def test_qa_query(tmp_path):
    store = make_store(tmp_path)
    # Insert a record with an embedding matching a simple embedder len-based
    records = [{"id": "x", "chunk": "abc", "embedding": [3.0], "title": "Doc"}]
    store.upsert(records)

    embedder = EmbeddingService(provider="mock", model="na", embedder=lambda texts: [[float(len(t))] for t in texts])
    llm = DummyLLM()
    qa = QAService(vector_store=store, embedder=embedder, llm_client=llm)

    ans = qa.query("abc")
    assert ans.text == "Answer"
    assert ans.citations
    assert llm.calls


def test_activity_summary_uses_filters(tmp_path):
    store = make_store(tmp_path)
    store.upsert([{"id": "x", "chunk": "activity", "embedding": [7.0], "title": "Activity", "org": "acme", "updated_at": "2025-01-01", "updated_ts": 1735689600}])
    embedder = EmbeddingService(provider="mock", model="na", embedder=lambda texts: [[float(len(t))] for t in texts])
    llm = DummyLLM()
    qa = QAService(vector_store=store, embedder=embedder, llm_client=llm)
    ans = qa.summarize_activity(org_name="acme", since="2024-12-01", until="2025-02-01")
    assert ans.text == "Answer"
