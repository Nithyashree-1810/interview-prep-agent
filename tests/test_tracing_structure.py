"""Verify what LangSmith would receive (names, tags, metadata, nesting) without any account or network."""
import uuid

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler

from app.chains import profile_chain
from app.graph import nodes, workflow
from app.utils.tracing import run_config, submit_feedback, tracing_enabled
from tests.helpers import PAGE, patch_pipeline


def _all_runs(run):
    yield run
    for child in run.child_runs:
        yield from _all_runs(child)


def test_trace_tree_has_readable_names_tags_and_metadata(monkeypatch):
    patch_pipeline(monkeypatch, pages=[PAGE])
    # use a REAL LangChain chain for the first step so its named run shows up in the trace
    llm = FakeListChatModel(responses=['{"skills": ["Python"], "projects": [], "roles": [], "experience_highlights": []}'])
    monkeypatch.setattr(profile_chain, "get_llm", lambda *a, **k: llm)
    monkeypatch.setattr(nodes, "get_profile_chain", profile_chain.get_profile_chain)
    workflow.get_graph.cache_clear()

    run_id = uuid.uuid4()
    collector = RunCollectorCallbackHandler()
    cfg = {**run_config("Acme", "Engineer", run_id), "callbacks": [collector]}
    workflow.get_graph().invoke(
        {"resume_text": "x" * 80, "jd_text": "jd", "company": "Acme", "role": "Engineer", "notes": []}, config=cfg
    )

    root = collector.traced_runs[0]
    assert root.name == "interview_prep_run"
    assert root.id == run_id                      # we choose the trace id, so feedback can target it
    assert "interview-prep" in root.tags
    assert root.metadata["company"] == "Acme" and root.metadata["role"] == "Engineer"
    assert "main_model" in root.metadata and "provider" in root.metadata

    names = {r.name for r in _all_runs(root)}
    assert {"parse_resume", "analyze_jd", "research_company", "extract_questions",
            "rank_questions", "generate_plan"} <= names           # every LangGraph node is a span
    assert "parse_resume_chain" in names                          # named LangChain chain inside the node


def test_tracing_is_off_without_credentials_and_feedback_is_a_noop():
    assert tracing_enabled() is False
    assert submit_feedback("run-id", "user_rating", 1.0) == {"status": "tracing_disabled"}
