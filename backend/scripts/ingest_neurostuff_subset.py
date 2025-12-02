import os
from datetime import datetime, timedelta, timezone
from typing import List, Dict

from dotenv import load_dotenv
from tqdm import tqdm
from qdrant_client import QdrantClient

from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter
from githuborg_chatbot.documents.chunker import Chunker
from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.vectorstore.qdrant import QdrantStore
from githuborg_chatbot.graph.builder import GraphBuilder
from githuborg_chatbot.query.openai_client import OpenAIClient
from githuborg_chatbot.query.qa import QAService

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


def build_records(adapter: GitHubSourceAdapter, org: str, since: str) -> List[Dict]:
    records: List[Dict] = []
    repos = [r for r in adapter.fetch_org_repos(org) if r.get("name") in WHITELIST]
    for repo in tqdm(repos, desc="repos"):
        name = repo.get("name")
        # Issues and comments for this repo only
        issues = list(adapter.fetch_repo_issues(org, name, since=since))
        for issue in tqdm(issues, desc=f"issues:{name}", leave=False):
            if issue.get("pull_request"):
                continue
            base = {
                "id": issue.get("id"),
                "source_type": "issue",
                "source_id": issue.get("number"),
                "org": org,
                "repo": name,
                "title": issue.get("title"),
                "text": issue.get("body") or "",
                "status": issue.get("state"),
                "url": issue.get("html_url"),
                "updated_at": issue.get("updated_at"),
            }
            records.append(base)
            try:
                comments = list(adapter.fetch_issue_comments(org, name, issue.get("number")))
            except Exception:
                comments = []
            for c in comments:
                records.append({
                    "id": c.get("id"),
                    "source_type": "issue_comment",
                    "source_id": issue.get("number"),
                    "org": org,
                    "repo": name,
                    "title": f"Issue comment #{issue.get('number')}",
                    "text": c.get("body") or "",
                    "status": issue.get("state"),
                    "url": c.get("html_url"),
                    "updated_at": c.get("updated_at"),
                })
        # PRs (capped, skip reviews/comments for speed)
        prs = list(adapter.fetch_repo_pull_requests(org, name, since=since))[:50]
        for pr in tqdm(prs, desc=f"prs:{name}", leave=False):
            records.append({
                "id": pr.get("id"),
                "source_type": "pr",
                "source_id": pr.get("number"),
                "org": org,
                "repo": name,
                "title": pr.get("title"),
                "text": pr.get("body") or "",
                "status": pr.get("state"),
                "url": pr.get("html_url"),
                "updated_at": pr.get("updated_at"),
            })
    return records


def main():
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    token = os.getenv("GITHUB_TOKEN")
    openai_key = os.getenv("OPENAI_API_KEY")
    qhost = os.getenv("QDRANT_HOST", "localhost")
    qport = int(os.getenv("QDRANT_PORT", "6333"))
    qurl = os.getenv("QDRANT_URL")
    if not token:
        raise SystemExit("GITHUB_TOKEN not set")
    if not openai_key:
        raise SystemExit("OPENAI_API_KEY not set")

    since = (datetime.now(timezone.utc) - timedelta(days=30)).date().isoformat()
    adapter = GitHubSourceAdapter(
        token=token,
        max_wait_seconds=int(os.getenv("GITHUB_MAX_WAIT_SECONDS", "300")),
        trust_cache=os.getenv("GITHUB_TRUST_CACHE", "false").lower() == "true",
    )
    records = build_records(adapter, "neurostuff", since)

    chunker = Chunker(max_tokens=256, overlap=32)
    chunks = chunker.chunk(records)

    embedder = EmbeddingService(provider="sentence-transformers", model="all-MiniLM-L6-v2")
    embedder._load_model()  # ensure model is available
    chunks = embedder.embed(
        chunks,
        batch_size=64,
        num_workers=os.cpu_count() or 4,
        show_progress=True,
    )

    if qurl:
        client = QdrantClient(url=qurl)
    elif qhost.startswith("http"):
        client = QdrantClient(url=qhost)
    else:
        client = QdrantClient(host=qhost, port=qport)
    vs = QdrantStore(client=client, collection="neurostuff_subset")
    graph = GraphBuilder(vector_store=vs)
    vs.upsert(chunks)
    graph.build(chunks)

    llm = OpenAIClient(api_key=openai_key, model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    qa = QAService(vector_store=vs, embedder=embedder, llm_client=llm)
    ans = qa.summarize_activity(org_name="neurostuff", since=since, until=None)
    print(f"Ingested {len(chunks)} chunks since {since}")
    print("Activity summary:\n", ans.text)


if __name__ == "__main__":
    main()
