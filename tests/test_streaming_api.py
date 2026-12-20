import json

from fastapi.testclient import TestClient

from app.main import app
from tests.helpers import PAGE, patch_pipeline

RESUME = ("Jane Doe\njane@example.com +91 98765 43210\n" + "Python FastAPI developer. " * 10).encode()


def _post(client, path, **extra):
    return client.post(
        path,
        files={"resume": ("cv.txt", RESUME)},
        data={"jd": "Python role", "company": "Acme", "role": "Engineer", **extra},
    )


def test_stream_emits_progress_then_result(monkeypatch):
    patch_pipeline(monkeypatch, pages=[PAGE])
    client = TestClient(app)
    resp = _post(client, "/analyze/stream")
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]

    assert events[0]["event"] == "start"
    steps = [e["node"] for e in events if e["event"] == "step"]
    assert set(steps) == {
        "parse_resume", "analyze_jd", "research_company",
        "extract_questions", "rank_questions", "generate_plan",
    }
    assert steps[-1] == "generate_plan"  # joins both branches, so it is always last
    assert events[-1]["event"] == "result"
    assert events[-1]["data"]["profile"]["skills"] == ["Python"]


def test_stream_reports_errors_as_events(monkeypatch):
    patch_pipeline(monkeypatch, pages=[PAGE])
    from app.graph import nodes
    from tests.helpers import Fake

    def boom(_):
        raise RuntimeError("model down")

    monkeypatch.setattr(nodes, "get_profile_chain", lambda: Fake(boom))
    resp = _post(TestClient(app), "/analyze/stream")
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    assert events[-1]["event"] == "error"
    assert "model down" in events[-1]["detail"]


def test_contact_details_are_masked_before_the_llm(monkeypatch):
    patch_pipeline(monkeypatch, pages=[PAGE])
    seen = {}
    from app.graph import nodes
    from app.schemas import ResumeProfile
    from tests.helpers import Fake

    def capture(x):
        seen["resume"] = x["resume"]
        return ResumeProfile(skills=["Python"])

    monkeypatch.setattr(nodes, "get_profile_chain", lambda: Fake(capture))
    _post(TestClient(app), "/analyze")
    assert "jane@example.com" not in seen["resume"] and "98765" not in seen["resume"]
    assert "[email]" in seen["resume"] and "[phone]" in seen["resume"]


def test_rejects_bad_upload():
    resp = TestClient(app).post(
        "/analyze/stream",
        files={"resume": ("cv.exe", b"x")},
        data={"jd": "a", "company": "b", "role": "c"},
    )
    assert resp.status_code == 400


def test_health_and_feedback_without_tracing():
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["tracing"] is False
    fb = client.post("/feedback", json={"run_id": "abc", "score": 1})
    assert fb.json() == {"status": "tracing_disabled"}
