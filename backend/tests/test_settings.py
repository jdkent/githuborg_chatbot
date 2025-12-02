import os
import pytest

from githuborg_chatbot.config.settings import AppConfig


def test_from_env_loads_required(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_ORG", "my-org")
    monkeypatch.setenv("QDRANT_HOST", "qdrant")
    monkeypatch.setenv("QDRANT_PORT", "6333")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "sentence-transformers")
    cfg = AppConfig.from_env()
    assert cfg.github.token == "token"
    assert cfg.github.org == "my-org"
    assert cfg.vectorstore.host == "qdrant"
    assert cfg.vectorstore.port == 6333
    assert cfg.embeddings.provider == "sentence-transformers"


def test_from_env_requires_token(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_ORG", raising=False)
    with pytest.raises(RuntimeError):
        AppConfig.from_env()
