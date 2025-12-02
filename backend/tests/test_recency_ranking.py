from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.query.qa import QAService
from githuborg_chatbot.vectorstore.base import VectorStore


class DummyLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return "Answer"


class StubStore(VectorStore):
    def query(self, query_vector=None, query_text=None, filters=None, top_k=10):
        return [
            {"id": "old", "chunk": "old", "score": 0.8, "updated_ts": 1000},
            {"id": "new", "chunk": "new", "score": 0.7, "updated_ts": 2000},
        ]

    def upsert(self, records):
        pass

    def list_artifacts(self, filters=None, limit=None):
        return []


def test_recency_rerank_prefers_newer():
    embedder = EmbeddingService(provider="mock", model="na", embedder=lambda texts: [[1.0]])
    llm = DummyLLM()
    store = StubStore()
    qa = QAService(vector_store=store, embedder=embedder, llm_client=llm)
    ans = qa.query("question", recency_weight=1.0)
    assert ans.citations[0]["id"] == "new"
