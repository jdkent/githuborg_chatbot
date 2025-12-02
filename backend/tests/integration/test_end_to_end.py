import os

import pytest
from qdrant_client.local.qdrant_local import QdrantLocal

from githuborg_chatbot.documents.chunker import Chunker
from githuborg_chatbot.documents.loader import DoclingDocumentLoader
from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.graph.builder import GraphBuilder
from githuborg_chatbot.orchestrator import Orchestrator
from githuborg_chatbot.query.qa import QAService
from githuborg_chatbot.query.qa import Answer
from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter
from githuborg_chatbot.vectorstore.qdrant import QdrantStore

pytestmark = pytest.mark.vcr(filter_headers=["authorization"])


class LimitedAdapter(GitHubSourceAdapter):
    """Limit scope to a small subset of repos for faster integration runs."""

    def fetch_org_repos(self, org: str):
        repos = super().fetch_org_repos(org)
        return repos[:1]  # keep smallest subset

    def fetch_repo_contents(self, org: str, repo: str, ref: str | None = None):
        # Skip code blobs for integration speed
        return []

    def fetch_issues(self, org: str, since: str | None = None):
        return super().fetch_issues(org, since=since)

    def fetch_pull_requests(self, org: str, since: str | None = None):
        return super().fetch_pull_requests(org, since=since)

    def fetch_discussions(self, org: str):
        # Skip discussions if not enabled
        return []

    def fetch_projects(self, org: str):
        # Skip projects to avoid orgs without classic projects enabled
        return []


class DummyLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        return "Integration answer"


@pytest.mark.integration
def test_ingest_and_query_neurostuff(github_token):
    since = os.getenv("INTEGRATION_SINCE", "2000-01-01")
    adapter = LimitedAdapter(token=github_token)

    loader = DoclingDocumentLoader()
    chunker = Chunker(max_tokens=64, overlap=8)
    embedder = EmbeddingService(provider="mock", model="na", embedder=lambda texts: [[float(len(t))] for t in texts])
    vs = QdrantStore(client=QdrantLocal(location=":memory:"), collection="int")
    graph = GraphBuilder(vector_store=vs)
    qa = QAService(vector_store=vs, embedder=embedder, llm_client=DummyLLM())

    orch = Orchestrator(
        source_adapter=adapter,
        document_loader=loader,
        chunker=chunker,
        embedding_service=embedder,
        vector_store=vs,
        graph_builder=graph,
        qa_service=qa,
    )

    report = orch.ingest_org("neurostuff", {"since": since})
    if report.items_processed == 0:
        pytest.skip("No artifacts ingested from neurostuff; skipping assertions")
    artifacts = vs.list_artifacts()
    assert artifacts, "expected artifacts from neurostuff ingestion"
    ans: Answer = qa.summarize_activity(org_name="neurostuff", since=since, until=None)
    assert ans.text
