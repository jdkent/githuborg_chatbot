import base64

from githuborg_chatbot.documents.chunker import Chunker
from githuborg_chatbot.documents.loader import DoclingDocumentLoader
from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.graph.builder import GraphBuilder, GraphSummary
from githuborg_chatbot.orchestrator import Orchestrator
from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter
from githuborg_chatbot.vectorstore.base import VectorStore


class FakeVectorStore(VectorStore):
    def __init__(self):
        self.upserts = []

    def upsert(self, records):
        self.upserts.extend(records)

    def query(self, query_vector=None, query_text=None, filters=None, top_k=10):
        return []

    def list_artifacts(self, filters=None, limit=None):
        return self.upserts[:limit] if limit else self.upserts


class FakeGraphBuilder(GraphBuilder):
    def __init__(self, vector_store=None):
        self.vector_store = vector_store
        self.built = False

    def build(self, artifacts):
        self.built = True
        return GraphSummary(edges_created=0, nodes_touched=len(list(artifacts)))


class FakeGitHubSource(GitHubSourceAdapter):
    def __init__(self):
        self.api_url = ""

    def fetch_org_repos(self, org):
        return [{"name": "repo1", "updated_at": "2025-01-01"}]

    def fetch_repo_contents(self, org, repo, ref=None):
        return [
            {"type": "blob", "path": "app.py", "sha": "abc", "url": "http://example.com"},
            {"type": "blob", "path": "big.py", "sha": "big", "url": "http://example.com"},
            {"type": "blob", "path": "image.png", "sha": "img", "url": "http://example.com"},
        ]

    def fetch_blob(self, org, repo, sha):
        if sha == "abc":
            content = base64.b64encode(b"print('hello')").decode()
        elif sha == "big":
            content = base64.b64encode(b"\n".join([b"line"] * 10001)).decode()
        else:
            content = ""
        return {"encoding": "base64", "content": content}

    def fetch_issues(self, org, since=None):
        return []

    def fetch_repo_issues(self, org, repo, since=None):
        return []

    def fetch_pull_requests(self, org, since=None):
        return []

    def fetch_repo_pull_requests(self, org, repo, since=None):
        return []

    def fetch_discussions(self, org, repo=None):
        return []

    def fetch_repo_milestones(self, org, repo):
        return []

    def fetch_projects_v2(self, org):
        return []


def test_code_blob_ingestion():
    loader = DoclingDocumentLoader()
    chunker = Chunker(max_tokens=50, overlap=0)
    embedder = EmbeddingService(provider="mock", model="na", embedder=lambda texts: [[float(len(t))] for t in texts])
    store = FakeVectorStore()
    graph = FakeGraphBuilder(vector_store=store)
    orch = Orchestrator(
        source_adapter=FakeGitHubSource(),
        document_loader=loader,
        chunker=chunker,
        embedding_service=embedder,
        vector_store=store,
        graph_builder=graph,
    )
    report = orch.ingest_org("acme", {})
    assert report.items_processed > 0
    # app.py ingested, big.py skipped, image skipped
    assert any(rec.get("source_type") == "code" and "print('hello')" in rec.get("chunk", "") for rec in store.upserts)
    assert all("big.py" not in rec.get("title", "") for rec in store.upserts)
