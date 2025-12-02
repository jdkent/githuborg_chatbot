"""Typed configuration for the chatbot service.

These models describe required environment variables (.env.example) and
provider selections. They are intentionally lightweight to avoid runtime deps
until wiring with pydantic or similar.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class GitHubConfig:
    """GitHub API configuration (read-only scopes for MVP)."""

    token: str
    org: str
    api_url: str = "https://api.github.com"


@dataclass
class VectorStoreConfig:
    """Vector store backend selection and connection details."""

    backend: str = "pgvector"  # pgvector|qdrant|chroma
    dsn: Optional[str] = None
    host: Optional[str] = None
    port: Optional[int] = None
    collection: str = "githuborg_chatbot"
    batch_size: int = 128
    timeout: Optional[float] = None
    wait: bool = True


@dataclass
class EmbeddingConfig:
    """Embedding provider selection and optional model name."""

    provider: str = "sentence-transformers"
    model: str = "all-MiniLM-L6-v2"
    api_key: Optional[str] = None


@dataclass
class AppConfig:
    """Top-level application configuration container."""

    github: GitHubConfig
    vectorstore: VectorStoreConfig
    embeddings: EmbeddingConfig
    environment: str = "local"

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load configuration from environment variables.

        Uses raw environment variables; .env loading can be added by callers
        (e.g., via python-dotenv or pydantic-settings).
        """
        token = os.environ.get("GITHUB_TOKEN")
        org = os.environ.get("GITHUB_ORG")
        if not token or not org:
            raise RuntimeError("GITHUB_TOKEN and GITHUB_ORG are required")

        github = GitHubConfig(
            token=token,
            org=org,
            api_url=os.environ.get("GITHUB_API_URL", "https://api.github.com"),
        )

        vectorstore = VectorStoreConfig(
            backend=os.environ.get("VECTORSTORE_BACKEND", "qdrant"),
            dsn=os.environ.get("VECTORSTORE_DSN"),
            host=os.environ.get("QDRANT_HOST"),
            port=int(os.environ["QDRANT_PORT"]) if "QDRANT_PORT" in os.environ else None,
            collection=os.environ.get("QDRANT_COLLECTION", "githuborg_chatbot"),
            batch_size=int(os.environ["QDRANT_BATCH_SIZE"]) if "QDRANT_BATCH_SIZE" in os.environ else 128,
            timeout=float(os.environ["QDRANT_TIMEOUT"]) if "QDRANT_TIMEOUT" in os.environ else None,
            wait=os.environ.get("QDRANT_WAIT", "true").lower() not in {"0", "false", "no"},
        )

        embeddings = EmbeddingConfig(
            provider=os.environ.get("EMBEDDING_PROVIDER", "sentence-transformers"),
            model=os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            api_key=os.environ.get("EMBEDDING_API_KEY"),
        )

        return cls(
            github=github,
            vectorstore=vectorstore,
            embeddings=embeddings,
            environment=os.environ.get("APP_ENV", "local"),
        )
