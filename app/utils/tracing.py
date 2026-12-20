"""LangSmith helpers: run configuration, status and user feedback.

Tracing itself is switched on purely by environment variables (LANGSMITH_TRACING=true plus
LANGSMITH_API_KEY); LangChain and LangGraph then trace every chain, node and LLM call automatically.
"""
import os
import uuid
from typing import Optional

from app.config import PROVIDER, resolve_model
from app.utils.logger import get_logger

log = get_logger(__name__)


def tracing_enabled() -> bool:
    try:
        from langsmith.utils import tracing_is_enabled

        return bool(tracing_is_enabled()) and bool(
            os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
        )
    except Exception:
        return False


def project_name() -> str:
    return os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "default"


def run_config(company: str, role: str, run_id: Optional[uuid.UUID] = None, **extra) -> dict:
    """Config for the root run: a readable name, tags to filter on, and metadata to compare runs by."""
    cfg = {
        "run_name": "interview_prep_run",
        "tags": ["interview-prep", f"provider:{PROVIDER}"],
        "metadata": {
            "company": company,
            "role": role,
            "provider": PROVIDER,
            "main_model": resolve_model("main"),
            "fast_model": resolve_model("fast"),
            **extra,
        },
    }
    if run_id is not None:
        cfg["run_id"] = run_id  # we choose the trace id so the UI can attach feedback to it
    return cfg


def submit_feedback(run_id: str, key: str, score: float, comment: str = "") -> dict:
    """Attach user feedback (e.g. thumbs up/down) to a trace. No-op when tracing is off."""
    if not tracing_enabled():
        return {"status": "tracing_disabled"}
    from langsmith import Client

    Client().create_feedback(run_id=run_id, key=key, score=score, comment=comment or None)
    return {"status": "ok"}
