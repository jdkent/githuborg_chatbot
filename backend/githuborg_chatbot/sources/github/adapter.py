"""GitHub API client wrapper for ingesting org artifacts."""
from __future__ import annotations

import json
import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import httpx
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type


logger = logging.getLogger(__name__)

_CACHE_DIR = Path(os.getenv("GOC_CACHE_DIR", Path.home() / ".cache" / "githuborg_chatbot"))
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
class GitHubSourceAdapter:
    """Fetches repositories, issues, pull requests, discussions, and wikis.

    Responsible for pagination, rate-limit handling, and shaping responses into
    normalized records ready for chunking/embedding.
    """

    def __init__(
        self,
        token: str | None = None,
        api_url: str = "https://api.github.com",
        api_version: str = "2022-11-28",
    ) -> None:
        self.token = token
        self.api_url = api_url.rstrip("/")
        self.api_version = api_version
        self._client = httpx.Client(
            base_url=self.api_url,
            headers=self._headers(),
            timeout=30.0,
        )

    def _headers(self) -> dict[str, str]:
        # Include preview header for Projects (classic) APIs to avoid 404s.
        headers = {
            "Accept": "application/vnd.github+json, application/vnd.github.inertia-preview+json",
            "X-GitHub-Api-Version": self.api_version,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _cache_key(self, url: str, q: dict) -> Path:
        key = f"{url}?{json.dumps(q, sort_keys=True)}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return _CACHE_DIR / f"{digest}.json"

    def _load_cache(self, url: str, q: dict) -> tuple[dict | None, dict]:
        path = self._cache_key(url, q)
        if not path.exists():
            return None, {}
        try:
            data = json.loads(path.read_text())
            headers = {}
            if etag := data.get("etag"):
                headers["If-None-Match"] = etag
            if lm := data.get("last_modified"):
                headers["If-Modified-Since"] = lm
            return data, headers
        except Exception:
            return None, {}

    def _save_cache(self, url: str, q: dict, resp: httpx.Response) -> None:
        etag = resp.headers.get("ETag")
        last_mod = resp.headers.get("Last-Modified")
        if not etag and not last_mod:
            return  # only cache when we have validators
        payload = {
            "etag": etag,
            "last_modified": last_mod,
            "body": resp.json(),
        }
        path = self._cache_key(url, q)
        try:
            path.write_text(json.dumps(payload))
        except Exception:
            pass

    def _save_gone(self, url: str, q: dict) -> None:
        """Persist that this endpoint returned 410 Gone to avoid retry loops."""
        path = self._cache_key(url, q)
        payload = {"etag": None, "last_modified": None, "body": [], "gone": True}
        try:
            path.write_text(json.dumps(payload))
        except Exception:
            pass

    def __init__(
        self,
        token: str | None = None,
        api_url: str = "https://api.github.com",
        api_version: str = "2022-11-28",
        max_wait_seconds: int = 300,
        trust_cache: bool = False,
    ) -> None:
        self.token = token
        self.api_url = api_url.rstrip("/")
        self.api_version = api_version
        self.max_wait_seconds = max_wait_seconds
        self.trust_cache = trust_cache
        self._client = httpx.Client(
            base_url=self.api_url,
            headers=self._headers(),
            timeout=30.0,
        )

    @retry(
        wait=wait_exponential(multiplier=1, min=5, max=60),
        stop=stop_after_attempt(5),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        reraise=True,
    )
    @retry(
        wait=wait_exponential(multiplier=1, min=5, max=60),
        stop=stop_after_attempt(5),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        reraise=True,
    )
    def _request(self, url: str, params: dict | None = None) -> tuple[object, dict]:
        q = dict(params) if params else {}
        cached, headers = self._load_cache(url, q)
        if cached is not None and cached.get("gone"):
            logger.warning("Cached as gone; skipping request to %s", url)
            return [], {"Link": ""}
        if cached is not None and self.trust_cache:
            return cached.get("body", []), {"Link": ""}
        while True:
            resp = self._client.get(url, params=q, headers=headers)
            link_header = resp.headers.get("Link", "")
            retry_after = resp.headers.get("Retry-After")
            remaining = resp.headers.get("X-RateLimit-Remaining")
            reset_at = resp.headers.get("X-RateLimit-Reset")

            # Respect rate limits and secondary limits
            if resp.status_code in (403, 429) or remaining == "0":
                wait_secs = 60
                reset_hint = None
                if retry_after:
                    try:
                        wait_secs = float(retry_after)
                    except Exception:
                        wait_secs = 60
                elif reset_at:
                    try:
                        wait_secs = max(1, int(reset_at) - int(time.time()))
                        reset_hint = int(reset_at)
                    except Exception:
                        wait_secs = 60
                if wait_secs > self.max_wait_seconds:
                    raise RuntimeError(
                        f"GitHub rate limit exceeded; next reset in {wait_secs:.0f}s "
                        f"(limit {self.max_wait_seconds}s). "
                        + (f"Reset at epoch {reset_hint}." if reset_hint else "")
                    )
                logger.warning("Rate limited on %s; sleeping %.1fs", url, wait_secs)
                time.sleep(wait_secs)
                continue

            if resp.status_code == 410:
                logger.warning("Endpoint returned 410 Gone: %s", url)
                self._save_gone(url, q)
                return [], {"Link": ""}

            if resp.status_code == 304 and cached:
                return cached.get("body", []), {"Link": link_header}

            resp.raise_for_status()
            body = resp.json()
            self._save_cache(url, q, resp)
            return body, {"Link": link_header}

    def _page(self, url: str, q: dict) -> tuple[list[dict], dict]:
        return self._request(url, q)

    def _paginate(self, url: str, params: dict[str, object] | None = None) -> Iterable[dict]:
        page = 1
        while True:
            q = {"per_page": 100, "page": page}
            if params:
                q.update(params)
            items, headers = self._page(url, q)
            if not items:
                break
            yield from items
            link = headers.get("Link", "")
            # If GitHub does not advertise a next page, stop to avoid looping on ignored page params.
            if 'rel="next"' not in link:
                break
            page += 1

    def fetch_org_repos(self, org: str) -> Sequence[Mapping[str, object]]:
        """Return repository metadata for an organization."""
        return list(self._paginate(f"/orgs/{org}/repos", params={"type": "all"}))

    def fetch_repo_contents(self, org: str, repo: str, ref: str | None = None) -> Iterable[Mapping[str, object]]:
        """Yield file snapshots/contents for a repository (tree listing)."""
        params = {"recursive": 1}
        if ref:
            params["sha"] = ref
        body, _ = self._request(f"/repos/{org}/{repo}/git/trees/HEAD", params=params)
        tree = body.get("tree", []) if isinstance(body, dict) else []
        for entry in tree:
            yield entry

    def fetch_blob(self, org: str, repo: str, sha: str) -> Mapping[str, object]:
        """Fetch blob content by sha."""
        body, _ = self._request(f"/repos/{org}/{repo}/git/blobs/{sha}")
        return body if isinstance(body, Mapping) else {}

    def fetch_issues(self, org: str, since: str | None = None) -> Iterable[Mapping[str, object]]:
        """Yield issues (open and closed) for all repos."""
        params = {"state": "all"}
        if since:
            params["since"] = since
        for repo in self.fetch_org_repos(org):
            name = repo["name"]
            yield from self._paginate(f"/repos/{org}/{name}/issues", params=params)

    def fetch_repo_issues(self, org: str, repo: str, since: str | None = None) -> Iterable[Mapping[str, object]]:
        """Yield issues for a specific repo."""
        params = {"state": "all"}
        if since:
            params["since"] = since
        yield from self._paginate(f"/repos/{org}/{repo}/issues", params=params)

    def fetch_issue_comments(self, org: str, repo: str, issue_number: int) -> Iterable[Mapping[str, object]]:
        """Yield comments for a specific issue."""
        try:
            yield from self._paginate(f"/repos/{org}/{repo}/issues/{issue_number}/comments")
        except httpx.HTTPStatusError:
            return

    def fetch_pull_requests(self, org: str, since: str | None = None) -> Iterable[Mapping[str, object]]:
        """Yield pull requests (open and closed) for all repos."""
        params = {"state": "all"}
        if since:
            params["since"] = since
        for repo in self.fetch_org_repos(org):
            name = repo["name"]
            yield from self._paginate(f"/repos/{org}/{name}/pulls", params=params)

    def fetch_repo_pull_requests(self, org: str, repo: str, since: str | None = None) -> Iterable[Mapping[str, object]]:
        """Yield pull requests for a specific repo."""
        params = {"state": "all"}
        if since:
            params["since"] = since
        yield from self._paginate(f"/repos/{org}/{repo}/pulls", params=params)

    def fetch_pr_reviews(self, org: str, repo: str, pr_number: int) -> Iterable[Mapping[str, object]]:
        """Yield reviews for a PR."""
        try:
            yield from self._paginate(f"/repos/{org}/{repo}/pulls/{pr_number}/reviews")
        except httpx.HTTPStatusError:
            return

    def fetch_pr_comments(self, org: str, repo: str, pr_number: int) -> Iterable[Mapping[str, object]]:
        """Yield review comments for a PR."""
        try:
            yield from self._paginate(f"/repos/{org}/{repo}/pulls/{pr_number}/comments")
        except httpx.HTTPStatusError:
            return

    def fetch_discussions(self, org: str, repo: str | None = None) -> Iterable[Mapping[str, object]]:
        """Yield discussions for a specific repo (or all repos if repo is None)."""
        targets = [{"name": repo}] if repo else list(self.fetch_org_repos(org))
        for r in targets:
            name = r["name"]
            try:
                yield from self._paginate(f"/repos/{org}/{name}/discussions")
            except httpx.HTTPStatusError:
                continue

    def fetch_repo_milestones(self, org: str, repo: str) -> Iterable[Mapping[str, object]]:
        """Yield milestones for a specific repo (classic project milestones)."""
        yield from self._paginate(f"/repos/{org}/{repo}/milestones", params={"state": "all"})

    # --- Projects V2 (projectsNext) REST endpoints ---
    # See https://docs.github.com/en/rest/projects/projects?apiVersion=2022-11-28
    def fetch_projects_v2(self, org: str) -> Iterable[Mapping[str, object]]:
        """Yield all Projects V2 for an org."""
        yield from self._paginate(f"/orgs/{org}/projectsV2")

    def fetch_project_v2(self, org: str, project_number: int) -> Mapping[str, object]:
        """Fetch a specific Project V2 by number."""
        body, _ = self._request(f"/orgs/{org}/projectsV2/{project_number}")
        return body if isinstance(body, Mapping) else {}

    def fetch_project_v2_items(self, org: str, project_number: int) -> Iterable[Mapping[str, object]]:
        """Yield items for a Project V2."""
        yield from self._paginate(f"/orgs/{org}/projectsV2/{project_number}/items")

    def fetch_project_v2_fields(self, org: str, project_number: int) -> Iterable[Mapping[str, object]]:
        """Yield fields for a Project V2."""
        yield from self._paginate(f"/orgs/{org}/projectsV2/{project_number}/fields")

    def fetch_wiki_pages(self, org: str, repo: str) -> Iterable[Mapping[str, object]]:
        """Yield wiki page metadata (GitHub API lacks direct wiki endpoints; placeholder for GHES/custom)."""
        return []
