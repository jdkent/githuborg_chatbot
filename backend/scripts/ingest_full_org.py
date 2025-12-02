"""
Ingest all repositories for a GitHub organization into the configured vector store.

Usage:
    PYTHONPATH=. python scripts/ingest_full_org.py --org neurostuff --since 2025-01-01

Environment:
    - .env is loaded automatically (GITHUB_TOKEN required; OPENAI_API_KEY needed only if QA is invoked).
    - QDRANT_HOST/QDRANT_PORT or QDRANT_URL configure the vector store connection.
"""
import argparse
import os
from datetime import datetime

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from githuborg_chatbot.config.settings import AppConfig
from githuborg_chatbot.documents.chunker import Chunker
from githuborg_chatbot.documents.loader import DoclingDocumentLoader
from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.graph.builder import GraphBuilder
from githuborg_chatbot.orchestrator import Orchestrator
from githuborg_chatbot.query.openai_client import OpenAIClient
from githuborg_chatbot.query.qa import QAService
from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter
from githuborg_chatbot.vectorstore.qdrant import QdrantStore


WHITELIST = {
    "neurostore",
    "NiMARE",
    "elsevier_coordinate_extractor",
    "ns-pond-ingestion-workflow",
    "neurostore-spec",
    "neurometabench",
    "compose-docs",
    "compose-runner",
    "NIMADS",
    "neurosynth-compose-notebook",
}


class WhitelistedAdapter(GitHubSourceAdapter):
    """Adapter that filters to a whitelist and skips archived repos."""

    def __init__(self, whitelist: set[str], *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.whitelist = whitelist

    def fetch_org_repos(self, org: str):
        repos = super().fetch_org_repos(org)
        return [
            r
            for r in repos
            if (not r.get("archived")) and (not self.whitelist or r.get("name") in self.whitelist)
        ]


def build_services(cfg: AppConfig) -> tuple[GitHubSourceAdapter, Orchestrator, QAService]:
    # Allow override via env LISTED_REPOS (comma-separated).
    env_list = os.getenv("LISTED_REPOS")
    whitelist = set(name.strip() for name in env_list.split(",") if name.strip()) if env_list else WHITELIST

    max_wait = int(os.getenv("GITHUB_MAX_WAIT_SECONDS", "300"))
    source = WhitelistedAdapter(
        whitelist=whitelist,
        token=cfg.github.token,
        api_url=cfg.github.api_url,
        max_wait_seconds=max_wait,
        trust_cache=os.getenv("GITHUB_TRUST_CACHE", "false").lower() == "true",
    )
    loader = DoclingDocumentLoader()
    chunker = Chunker()

    embedder = EmbeddingService(
        provider=cfg.embeddings.provider,
        model=cfg.embeddings.model,
        api_key=cfg.embeddings.api_key,
    )

    # Prefer URL if provided; otherwise host/port. Accept host values that already include protocol.
    qdrant_client: QdrantClient
    if url := os.getenv("QDRANT_URL"):
        qdrant_client = QdrantClient(url=url)
    else:
        host = cfg.vectorstore.host or "localhost"
        if host.startswith("http://") or host.startswith("https://"):
            qdrant_client = QdrantClient(url=host)
        else:
            qdrant_client = QdrantClient(
                host=host,
                port=cfg.vectorstore.port or 6333,
            )
    vs = QdrantStore(
        client=qdrant_client,
        collection=cfg.vectorstore.collection,
        batch_size=cfg.vectorstore.batch_size,
        timeout=cfg.vectorstore.timeout,
        wait=cfg.vectorstore.wait,
    )
    graph = GraphBuilder(vector_store=vs)

    # OpenAI is optional; ingestion works without it. Summary will require it.
    llm = OpenAIClient(api_key=cfg.embeddings.api_key, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    qa = QAService(vector_store=vs, embedder=embedder, llm_client=llm)

    orch = Orchestrator(
        source_adapter=source,
        document_loader=loader,
        chunker=chunker,
        embedding_service=embedder,
        vector_store=vs,
        graph_builder=graph,
        qa_service=qa,
    )
    return source, orch, qa


def parse_args():
    parser = argparse.ArgumentParser(description="Ingest all repos for a GitHub org into Qdrant.")
    parser.add_argument("--org", default=os.getenv("GITHUB_ORG"), help="GitHub organization (defaults to GITHUB_ORG)")
    parser.add_argument("--since", default=None, help="ISO date string; only ingest items updated on/after this date")
    parser.add_argument("--until", default=None, help="ISO date string upper bound")
    parser.add_argument("--summary", action="store_true", help="Print an activity summary after ingestion")
    return parser.parse_args()


def main():
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    args = parse_args()

    # Allow CLI org override even if GITHUB_ORG not set.
    if args.org:
        os.environ["GITHUB_ORG"] = args.org

    cfg = AppConfig.from_env()
    org = cfg.github.org
    if not org:
        raise SystemExit("GitHub org must be provided via --org or GITHUB_ORG")

    params = {}
    if args.since:
        params["since"] = args.since
    if args.until:
        params["until"] = args.until

    _, orch, qa = build_services(cfg)
    report = orch.ingest_org(org, params)
    window = ""
    if args.since:
        window += f" since {args.since}"
    if args.until:
        window += f" until {args.until}"
    print(f"Ingested {report.items_processed} items from org '{org}'{window}")

    if args.summary:
        since_for_summary = args.since or datetime(1970, 1, 1).date().isoformat()
        ans = qa.summarize_activity(org_name=org, since=since_for_summary, until=args.until, use_all=True, max_items=None)
        print("Activity summary:\n", ans.text)


if __name__ == "__main__":
    main()
