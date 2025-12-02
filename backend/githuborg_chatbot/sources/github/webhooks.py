"""Webhook handler for incremental updates from GitHub."""
from __future__ import annotations

from typing import Mapping


class WebhookHandler:
    """Parses GitHub webhook payloads and routes to refresh logic."""

    def __init__(self, orchestrator: "Orchestrator") -> None:
        self.orchestrator = orchestrator

    def handle_event(self, event: Mapping[str, object]) -> None:
        """Dispatch webhook event to the orchestrator refresh flow."""
        raise NotImplementedError
