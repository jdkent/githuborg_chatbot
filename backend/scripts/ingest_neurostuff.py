import os
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from qdrant_client.local.qdrant_local import QdrantLocal

from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter
from githuborg_chatbot.documents.loader import DoclingDocumentLoader
from githuborg_chatbot.documents.chunker import Chunker
from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.vectorstore.qdrant import QdrantStore
from githuborg_chatbot.graph.builder import GraphBuilder
from githuborg_chatbot.orchestrator import Orchestrator
from githuborg_chatbot.query.qa import QAService


def main():
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise SystemExit("GITHUB_TOKEN not set")

    since = (datetime.now(timezone.utc) - timedelta(days=30)).date().isoformat()
    adapter = GitHubSourceAdapter(
        token=token,
        max_wait_seconds=int(os.getenv("GITHUB_MAX_WAIT_SECONDS", "300")),
        trust_cache=os.getenv("GITHUB_TRUST_CACHE", "false").lower() == "true",
    )
    loader = DoclingDocumentLoader()
    chunker = Chunker(max_tokens=128, overlap=16)
    # Replace embedder with your real model/provider
    embedder = EmbeddingService(provider="mock", model="na", embedder=lambda texts: [[float(len(t))] for t in texts])
    vs = QdrantStore(client=QdrantLocal(location=":memory:"), collection="neurostuff")
    graph = GraphBuilder(vector_store=vs)

    class DummyLLM:
        def chat(self, messages):
            return "Summary placeholder"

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
    print(f"Ingested {report.items_processed} items since {since}")

    ans = qa.summarize_activity(org_name="neurostuff", since=since, until=None)
    print("Activity summary:\n", ans.text)


if __name__ == "__main__":
    main()
