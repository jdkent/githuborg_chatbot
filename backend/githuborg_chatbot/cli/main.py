"""Typer CLI wiring to orchestrator and QA services."""
from __future__ import annotations

import typer
from pathlib import Path
from dotenv import load_dotenv

from githuborg_chatbot.factory import build_services
from githuborg_chatbot.orchestrator import Orchestrator


# Load environment variables from project-level .env if present.
load_dotenv(dotenv_path=Path(__file__).resolve().parents[3] / ".env")

app = typer.Typer(help="GitHub Org Priority Chatbot")


@app.command()
def ingest_org(org: str) -> None:
    """Ingest GitHub org artifacts."""
    source, loader, chunker, embedder, vs, graph, qa = build_services()
    orch = Orchestrator(
        source_adapter=source,
        document_loader=loader,
        chunker=chunker,
        embedding_service=embedder,
        vector_store=vs,
        graph_builder=graph,
        qa_service=qa,
    )
    report = orch.ingest_org(org, config={})
    typer.echo(f"Ingested org {org}: {report.items_processed} items, failures={report.items_failed}")


@app.command()
def ingest_docs(path: str) -> None:
    """Ingest external documents from a path or URL."""
    source, loader, chunker, embedder, vs, graph, qa = build_services()
    orch = Orchestrator(
        source_adapter=source,
        document_loader=loader,
        chunker=chunker,
        embedding_service=embedder,
        vector_store=vs,
        graph_builder=graph,
        qa_service=qa,
    )
    report = orch.ingest_documents([path])
    typer.echo(f"Ingested docs: {report.items_processed} items, failures={report.items_failed}")


@app.command()
def query(prompt: str, model: str = typer.Option("gpt-4o-mini", help="OpenAI model")) -> None:
    """Ask a question about the org and print the answer."""
    _, _, _, embedder, vs, graph, qa = build_services()
    if hasattr(qa.llm_client, "model"):
        qa.llm_client.model = model
    ans = qa.query(prompt)
    typer.echo(ans.text)
    typer.echo("\nCitations:")
    for c in ans.citations:
        typer.echo(f"- {c.get('title')} ({c.get('url')}) score={c.get('score')}")


@app.command()
def activity(org: str, since: str, until: str | None = None, model: str = typer.Option("gpt-4o-mini", help="OpenAI model")) -> None:
    """Summarize org activity for a time window."""
    _, _, _, embedder, vs, graph, qa = build_services()
    if hasattr(qa.llm_client, "model"):
        qa.llm_client.model = model
    ans = qa.summarize_activity(org_name=org, since=since, until=until)
    typer.echo(ans.text)
