"""Orchestration layer for ingestion and graph maintenance."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence
from datetime import datetime
import httpx

from githuborg_chatbot.documents.chunker import Chunker
from githuborg_chatbot.documents.loader import DoclingDocumentLoader
from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.graph.builder import GraphBuilder, GraphSummary
from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter
from githuborg_chatbot.vectorstore.base import VectorStore
from githuborg_chatbot.query.qa import Answer, QAService

@dataclass
class IngestReport:
    """Lightweight report about an ingestion run."""

    items_processed: int = 0
    items_failed: int = 0
    notes: str | None = None


class Orchestrator:
    """Coordinates ingestion of GitHub artifacts and external documents.

    This wires together the GitHubSourceAdapter, DocumentLoader/Chunker,
    EmbeddingService, VectorStore, and GraphBuilder.
    """

    def __init__(
        self,
        source_adapter: GitHubSourceAdapter,
        document_loader: DoclingDocumentLoader,
        chunker: Chunker,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        graph_builder: GraphBuilder,
        qa_service: QAService | None = None,
    ) -> None:
        self.source_adapter = source_adapter
        self.document_loader = document_loader
        self.chunker = chunker
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.graph_builder = graph_builder
        self.qa_service = qa_service
        self._milestones: dict[int, dict[str, Any]] = {}
        self._projects: list[dict[str, Any]] = []

    def _parse_ts(self, value: str | None) -> float | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except Exception:
            return None

    def _embed_and_store(self, records: Iterable[Mapping[str, Any]]) -> IngestReport:
        chunked = self.chunker.chunk(records)
        embedded = self.embedding_service.embed(chunked)
        self.vector_store.upsert(embedded)
        self.graph_builder.build(embedded)
        return IngestReport(items_processed=len(embedded))

    def ingest_org(self, org_name: str, config: Mapping[str, Any]) -> IngestReport:
        """Fetch and index GitHub org artifacts (code/issues/PRs/etc.)."""
        records: list[Mapping[str, Any]] = []
        since = config.get("since")

        repos = self.source_adapter.fetch_org_repos(org_name)
        # Fetch org-level projects (V2) once; milestones fetched per repo via fetch_projects.
        try:
            projects_v2 = list(self.source_adapter.fetch_projects_v2(org_name))
        except Exception:
            projects_v2 = []

        for repo in repos:
            repo_name = repo.get("name")
            # Cache milestones for linking
            for proj in self.source_adapter.fetch_repo_milestones(org_name, repo_name):
                # Only milestones in repos have numbers; org projects may not
                if proj.get("number"):
                    self._milestones[proj["number"]] = proj
            # Issues
            for issue in self.source_adapter.fetch_repo_issues(org_name, repo_name, since=since):
                if issue.get("pull_request"):
                    continue
                base_rec = {
                    "id": issue.get("id"),
                    "source_type": "issue",
                    "source_id": issue.get("number"),
                    "org": org_name,
                    "repo": repo_name,
                    "title": issue.get("title"),
                    "text": issue.get("body") or "",
                    "status": issue.get("state"),
                    "url": issue.get("html_url"),
                    "updated_at": issue.get("updated_at"),
                    "updated_ts": self._parse_ts(issue.get("updated_at")),
                    "milestone": issue.get("milestone", {}).get("number") if issue.get("milestone") else None,
                }
                records.append(base_rec)
                # Issue comments
                for c in self.source_adapter.fetch_issue_comments(org_name, repo_name, issue.get("number")):
                    records.append(
                        {
                            "id": c.get("id"),
                            "source_type": "issue_comment",
                            "source_id": issue.get("number"),
                            "org": org_name,
                            "repo": repo_name,
                            "title": f"Issue comment #{issue.get('number')}",
                            "text": c.get("body") or "",
                            "status": issue.get("state"),
                            "url": c.get("html_url"),
                            "updated_at": c.get("updated_at"),
                            "updated_ts": self._parse_ts(c.get("updated_at")),
                        }
                    )
            # PRs
            for pr in self.source_adapter.fetch_repo_pull_requests(org_name, repo_name, since=since):
                base_pr = {
                    "id": pr.get("id"),
                    "source_type": "pr",
                    "source_id": pr.get("number"),
                    "org": org_name,
                    "repo": repo_name,
                    "title": pr.get("title"),
                    "text": pr.get("body") or "",
                    "status": pr.get("state"),
                    "url": pr.get("html_url"),
                    "updated_at": pr.get("updated_at"),
                    "updated_ts": self._parse_ts(pr.get("updated_at")),
                    "milestone": pr.get("milestone", {}).get("number") if pr.get("milestone") else None,
                }
                records.append(base_pr)
                # PR reviews
                for rev in self.source_adapter.fetch_pr_reviews(org_name, repo_name, pr.get("number")):
                    records.append(
                        {
                            "id": rev.get("id"),
                            "source_type": "pr_review",
                            "source_id": pr.get("number"),
                            "org": org_name,
                            "repo": repo_name,
                            "title": f"PR review #{pr.get('number')}",
                            "text": rev.get("body") or "",
                            "status": pr.get("state"),
                            "url": rev.get("html_url"),
                            "updated_at": rev.get("submitted_at") or pr.get("updated_at"),
                            "updated_ts": self._parse_ts(rev.get("submitted_at") or pr.get("updated_at")),
                        }
                    )
                # PR review comments
                for c in self.source_adapter.fetch_pr_comments(org_name, repo_name, pr.get("number")):
                    records.append(
                        {
                            "id": c.get("id"),
                            "source_type": "pr_comment",
                            "source_id": pr.get("number"),
                            "org": org_name,
                            "repo": repo_name,
                            "title": f"PR comment #{pr.get('number')}",
                            "text": c.get("body") or "",
                            "status": pr.get("state"),
                            "url": c.get("html_url"),
                            "updated_at": c.get("updated_at"),
                            "updated_ts": self._parse_ts(c.get("updated_at")),
                        }
                    )
            # Discussions
            for disc in self.source_adapter.fetch_discussions(org_name, repo=repo_name):
                records.append(
                    {
                        "id": disc.get("id"),
                        "source_type": "discussion",
                        "source_id": disc.get("number"),
                        "org": org_name,
                        "repo": repo_name,
                        "title": disc.get("title"),
                        "text": disc.get("body") or "",
                        "status": disc.get("state"),
                        "url": disc.get("html_url"),
                        "updated_at": disc.get("updated_at"),
                        "updated_ts": self._parse_ts(disc.get("updated_at")),
                    }
                )
            # Projects/milestones
            # (Handled after repo loop to avoid duplicates)
            # Code tree (store file paths as metadata; content retrieval can be added later)
            for entry in self.source_adapter.fetch_repo_contents(org_name, repo_name):
                if entry.get("type") != "blob":
                    continue
                path = entry.get("path", "")
                allowed_ext = {
                    ".py",
                    ".js",
                    ".ts",
                    ".tsx",
                    ".jsx",
                    ".java",
                    ".go",
                    ".rb",
                    ".rs",
                    ".cpp",
                    ".c",
                    ".cc",
                    ".cxx",
                    ".h",
                    ".hpp",
                    ".cs",
                    ".php",
                    ".html",
                    ".css",
                    ".scss",
                    ".json",
                    ".yaml",
                    ".yml",
                    ".toml",
                    ".ini",
                    ".sh",
                    ".sql",
                    ".txt",
                }
                if not any(path.endswith(ext) for ext in allowed_ext):
                    continue
                try:
                    blob = self.source_adapter.fetch_blob(org_name, repo_name, entry.get("sha"))
                except httpx.HTTPStatusError as exc:
                    # Skip blobs we cannot fetch (e.g., permission or secondary rate limits)
                    continue
                content = blob.get("content")
                decoded = ""
                if blob.get("encoding") == "base64" and content:
                    import base64

                    try:
                        normalized = "".join(content.split())  # strip newlines/whitespace
                        padding = "=" * (-len(normalized) % 4)
                        decoded_bytes = base64.b64decode(normalized + padding, validate=False)
                        decoded = decoded_bytes.decode("utf-8", errors="ignore")
                    except Exception:
                        decoded = ""
                # Skip very large files
                if len(decoded.splitlines()) > 10000:
                    continue
                records.append(
                    {
                        "id": entry.get("sha"),
                        "source_type": "code",
                        "source_id": entry.get("path"),
                        "org": org_name,
                        "repo": repo_name,
                        "title": entry.get("path"),
                        "text": decoded or entry.get("path"),
                        "status": "current",
                        "url": entry.get("url"),
                        "updated_at": repo.get("updated_at"),
                        "updated_ts": self._parse_ts(repo.get("updated_at")),
                        "type": "code",
                    }
                )

        # Add Projects V2
        for proj in projects_v2:
            records.append(
                {
                    "id": proj.get("id"),
                    "source_type": "project_v2",
                    "source_id": proj.get("number") or proj.get("id"),
                    "org": org_name,
                    "repo": None,
                    "title": proj.get("title") or proj.get("name"),
                    "text": proj.get("short_description") or proj.get("description") or "",
                    "status": "closed" if proj.get("closed") else "open",
                    "url": proj.get("url") or proj.get("html_url"),
                    "updated_at": proj.get("updated_at") or proj.get("created_at"),
                    "updated_ts": self._parse_ts(proj.get("updated_at") or proj.get("created_at")),
                }
            )

        return self._embed_and_store(records)

    def ingest_documents(
        self, inputs: Sequence[str], metadata: Optional[Mapping[str, Any]] = None
    ) -> IngestReport:
        """Load external documents/URLs, chunk, embed, and upsert into the vector store."""
        docs = self.document_loader.load(inputs)
        records = []
        for doc in docs:
            rec = dict(doc)
            if metadata:
                rec.update(metadata)
            records.append(rec)
        return self._embed_and_store(records)

    def refresh_from_webhook(self, event: Mapping[str, Any]) -> IngestReport:
        """Handle webhook/polling events to incrementally refresh embeddings and graph edges."""
        org = event.get("organization", {}).get("login") or event.get("org")
        if not org:
            return IngestReport(items_processed=0, notes="no org in event")
        # Simple strategy: re-ingest the org; can be optimized by event type.
        return self.ingest_org(org, config={})

    def build_graph(self, org_name: str, config: Mapping[str, Any]) -> "GraphSummary":
        """Invoke GraphBuilder to extract and persist link edges for an org."""
        # Placeholder: run graph builder on stored artifacts if available via vector store listing.
        artifacts = self.vector_store.list_artifacts(filters={"org": org_name})
        return self.graph_builder.build(artifacts)

    def summarize_activity(
        self, org_name: str, since: str, until: Optional[str] = None
    ) -> "Answer":
        """Produce a time-bounded activity summary with linked artifacts."""
        if not self.qa_service:
            raise RuntimeError("QAService is not configured")
        return self.qa_service.summarize_activity(org_name=org_name, since=since, until=until)
