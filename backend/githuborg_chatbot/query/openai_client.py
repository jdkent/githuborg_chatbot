"""Minimal OpenAI chat client wrapper."""
from __future__ import annotations

from typing import List, Optional

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


class OpenAIClient:
    """Thin wrapper over OpenAI chat completions (v1+ SDK)."""

    def __init__(self, api_key: Optional[str], model: str = "gpt-4o-mini", base_url: Optional[str] = None) -> None:
        if OpenAI is None:
            raise RuntimeError("openai package not installed; add openai extra")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def chat(self, messages: List[dict]) -> str:
        resp = self.client.chat.completions.create(model=self.model, messages=messages)
        return resp.choices[0].message.content or ""
