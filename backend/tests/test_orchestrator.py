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
        self.list_called = False

    def upsert(self, records):
        self.upserts.extend(records)

    def query(self, query_vector=None, query_text=None, filters=None, top_k=10):
        return []

    def list_artifacts(self, filters=None, limit=None):
        self.list_called = True
        return self.upserts[:limit] if limit else self.upserts


class FakeGraphBuilder(GraphBuilder):
    def __init__(self, vector_store=None):
        self.built = False
        self.last_input = None

    def build(self, artifacts):
        self.built = True
        self.last_input = list(artifacts)
        return GraphSummary(edges_created=0, nodes_touched=len(self.last_input))


class FakeGitHubSource(GitHubSourceAdapter):
    def __init__(self):
        self.api_url = ""

    def fetch_org_repos(self, org):
        return [{"name": "repo1", "updated_at": "2025-01-01"}]

    def fetch_repo_contents(self, org, repo, ref=None):
        return [{"type": "blob", "path": "README.md", "sha": "abc", "url": "http://example.com"}]

    def fetch_blob(self, org, repo, sha):
        return {"encoding": "base64", "content": base64.b64encode(b"code").decode()}

    def fetch_issues(self, org, since=None):
        return []

    def fetch_repo_issues(self, org, repo, since=None):
        return [{"id": 1, "number": 1, "title": "Issue", "body": "Fix bug", "state": "open", "html_url": "http://issue", "updated_at": "2025-01-02"}]

    def fetch_issue_comments(self, org, repo, issue_number):
        return [{"id": 10, "body": "issue comment", "html_url": "http://ic", "updated_at": "2025-01-02"}]

    def fetch_pull_requests(self, org, since=None):
        return []

    def fetch_repo_pull_requests(self, org, repo, since=None):
        return [{"id": 2, "number": 2, "title": "PR", "body": "Add feature", "state": "closed", "html_url": "http://pr", "updated_at": "2025-01-03"}]

    def fetch_pr_reviews(self, org, repo, pr_number):
        return [{"id": 11, "body": "pr review", "html_url": "http://prr", "submitted_at": "2025-01-03"}]

    def fetch_pr_comments(self, org, repo, pr_number):
        return [{"id": 12, "body": "pr comment", "html_url": "http://prc", "updated_at": "2025-01-03"}]

    def fetch_discussions(self, org, repo=None):
        return [{"id": 3, "number": 3, "title": "Discussion", "body": "Talk", "state": "open", "html_url": "http://disc", "updated_at": "2025-01-04"}]

    def fetch_repo_milestones(self, org, repo):
        return [{"id": 4, "number": 99, "name": "Project", "body": "Plan", "state": "open", "html_url": "http://proj", "updated_at": "2025-01-05"}]

    def fetch_projects_v2(self, org):
        return []


def test_ingest_documents(tmp_path):
    loader = DoclingDocumentLoader()
    chunker = Chunker(max_tokens=3, overlap=1)
    embedder = EmbeddingService(provider="mock", model="na", embedder=lambda texts: [[float(len(t))] for t in texts])
    store = FakeVectorStore()
    graph = FakeGraphBuilder()
    orch = Orchestrator(
        source_adapter=FakeGitHubSource(),
        document_loader=loader,
        chunker=chunker,
        embedding_service=embedder,
        vector_store=store,
        graph_builder=graph,
    )
    doc = tmp_path / "d.txt"
    doc.write_text("hello world", encoding="utf-8")
    report = orch.ingest_documents([str(doc)])
    assert report.items_processed > 0
    assert store.upserts
    assert graph.built


def test_ingest_org():
    loader = DoclingDocumentLoader()
    chunker = Chunker(max_tokens=10, overlap=0)
    embedder = EmbeddingService(provider="mock", model="na", embedder=lambda texts: [[float(len(t))] for t in texts])
    store = FakeVectorStore()
    graph = FakeGraphBuilder()
    orch = Orchestrator(
        source_adapter=FakeGitHubSource(),
        document_loader=loader,
        chunker=chunker,
        embedding_service=embedder,
        vector_store=store,
        graph_builder=graph,
    )
    report = orch.ingest_org("acme", {"since": "2025-01-01"})
    assert report.items_processed > 0
    assert store.upserts
    assert graph.built
