"""Smoke-test the LangGraph wiring with fake chains (no network, no API keys)."""
from app.graph import workflow
from app.schemas import CompanyInsights
from tests.helpers import PAGE, Fake, patch_pipeline


def test_graph_runs_end_to_end(monkeypatch):
    patch_pipeline(monkeypatch, pages=[PAGE])
    out = workflow.run_workflow("resume " * 20, "jd text", "Acme", "Engineer")

    assert out["profile"]["skills"] == ["Python"]
    assert out["jd_analysis"]["missing_skills"] == ["Docker"]
    assert out["company_questions"][0]["question"] == "Explain REST?"
    cats = [q["category"] for q in out["plan"]["questions"]]
    assert cats == ["Company-Reported", "JD Gap"]  # company questions come from ranked data
    assert out["plan"]["questions"][0]["frequency"] == 1
    assert out["run_id"] and out["elapsed_seconds"] >= 0


def test_plan_failure_falls_back(monkeypatch):
    patch_pipeline(monkeypatch, pages=[])
    from app.graph import nodes

    def boom(_):
        raise RuntimeError("tool_use_failed")

    monkeypatch.setattr(nodes, "get_prep_chain", lambda: Fake(boom))
    out = workflow.run_workflow("resume " * 20, "jd text", "Acme", "Engineer")
    assert out["plan"]["preparation_plan"] == ["Learn/revise: Docker"]
    assert any("failed" in n for n in out["notes"])


def test_injected_pages_skip_web_research(monkeypatch):
    patch_pipeline(monkeypatch)  # note: fetch_pages NOT patched; it must never be called
    from app.graph import nodes

    def forbidden(*a, **k):
        raise AssertionError("web research should be skipped when pages are supplied")

    monkeypatch.setattr(nodes, "fetch_pages", forbidden)
    out = workflow.run_workflow("resume " * 20, "jd", "Acme", "Eng", pages=[PAGE])
    assert out["company_questions"][0]["question"] == "Explain REST?"


def test_extraction_results_are_cached(monkeypatch):
    extract = patch_pipeline(monkeypatch, pages=[PAGE])
    workflow.run_workflow("resume " * 20, "jd", "Acme", "Eng")
    first = extract.calls
    assert first >= 1
    workflow.run_workflow("resume " * 20, "jd", "Acme", "Eng")
    assert extract.calls == first  # second run: every chunk came from the cache


def test_failed_extraction_is_not_cached(monkeypatch):
    def boom(_):
        raise RuntimeError("429")

    extract = patch_pipeline(monkeypatch, extract=Fake(boom), pages=[PAGE])
    # Fake.batch re-raises, so emulate return_exceptions via a chain whose batch returns exceptions
    class Flaky:
        calls = 0

        def batch(self, xs, **kw):
            Flaky.calls += len(xs)
            return [RuntimeError("429") for _ in xs]

    from app.graph import nodes

    monkeypatch.setattr(nodes, "get_extract_chain", lambda: Flaky())
    workflow.get_graph.cache_clear()
    workflow.run_workflow("resume " * 20, "jd", "Acme", "Eng")
    workflow.run_workflow("resume " * 20, "jd", "Acme", "Eng")
    assert Flaky.calls == 2  # retried on the second run, not served from cache
