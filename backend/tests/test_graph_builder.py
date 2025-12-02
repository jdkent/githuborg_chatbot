from githuborg_chatbot.graph.builder import GraphBuilder
from githuborg_chatbot.graph.builder import GraphSummary
from githuborg_chatbot.vectorstore.base import VectorStore


class FakeStore(VectorStore):
    def __init__(self):
        self.upserts = []

    def upsert(self, records):
        self.upserts.extend(records)

    def query(self, query_vector=None, query_text=None, filters=None, top_k=10):
        return []

    def list_artifacts(self, filters=None, limit=None):
        return []


def test_milestone_edges_added():
    store = FakeStore()
    gb = GraphBuilder(vector_store=store)
    art = [{"id": "1", "source_type": "issue", "source_id": 1, "text": "See #2", "milestone": 5}]
    summary = gb.build(art)
    assert summary.edges_created == 2
    assert any("milestone:5" in rec.get("target") for rec in store.upserts)
