"""Factory helpers to wire core services from environment config."""
from __future__ import annotations

from githuborg_chatbot.config.settings import AppConfig
from githuborg_chatbot.documents.chunker import Chunker
from githuborg_chatbot.documents.loader import DoclingDocumentLoader
from githuborg_chatbot.embeddings.service import EmbeddingService
from githuborg_chatbot.graph.builder import GraphBuilder
from githuborg_chatbot.query.openai_client import OpenAIClient
from githuborg_chatbot.query.qa import QAService
from githuborg_chatbot.sources.github.adapter import GitHubSourceAdapter
from qdrant_client import QdrantClient

from githuborg_chatbot.vectorstore.qdrant import QdrantStore


def build_services() -> tuple[GitHubSourceAdapter, DoclingDocumentLoader, Chunker, EmbeddingService, QdrantStore, GraphBuilder, QAService]:
    cfg = AppConfig.from_env()

    source = GitHubSourceAdapter(token=cfg.github.token, api_url=cfg.github.api_url)
    loader = DoclingDocumentLoader()
    chunker = Chunker()

    embedder = EmbeddingService(
        provider=cfg.embeddings.provider,
        model=cfg.embeddings.model,
        api_key=cfg.embeddings.api_key,
    )

    client: QdrantClient | None = None
    host = cfg.vectorstore.host or "localhost"
    if host.startswith("http://") or host.startswith("https://"):
        client = QdrantClient(url=host, timeout=cfg.vectorstore.timeout)
    vs = QdrantStore(
        client=client,
        host=None if client else host,
        port=None if client else (cfg.vectorstore.port or 6333),
        collection=cfg.vectorstore.collection,
        batch_size=cfg.vectorstore.batch_size,
        timeout=cfg.vectorstore.timeout,
        wait=cfg.vectorstore.wait,
    )

    graph = GraphBuilder(vector_store=vs)

    # Default to OpenAI client; can be swapped by callers if needed.
    llm = OpenAIClient(api_key=cfg.embeddings.api_key, model="gpt-4o-mini")
    qa = QAService(vector_store=vs, embedder=embedder, llm_client=llm)

    return source, loader, chunker, embedder, vs, graph, qa
