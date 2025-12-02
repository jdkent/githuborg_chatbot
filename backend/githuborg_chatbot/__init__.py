"""GitHub Org Priority Chatbot package.

Provides orchestrated ingestion of GitHub/org knowledge plus RAG querying.
"""

from .orchestrator import IngestReport, Orchestrator
from .query.qa import QAService

__all__ = ["Orchestrator", "IngestReport", "QAService"]
