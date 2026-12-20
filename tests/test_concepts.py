from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.chains import concept_chain
from app.chains.base import build_structured_chain
from app.main import app
from app.prompts.concept import CONCEPT_PROMPT
from app.schemas.concept import ConceptNote

NOTE_JSON = (
    '{"topic": "Graphs", "explanation": "A graph is nodes and edges.", "key_points": ["BFS", "DFS"],'
    ' "follow_up_questions": [{"question": "BFS vs DFS?", "answer": "Queue vs stack."}]}'
)


def test_concept_note_parses_via_json_fallback():
    llm = FakeListChatModel(responses=["Here:\n```json\n" + NOTE_JSON + "\n```"])
    chain = build_structured_chain(CONCEPT_PROMPT, llm, ConceptNote, retries=1)
    note = chain.invoke(
        {"company": "A", "role": "B", "round": "Technical", "topic": "Graphs",
         "questions": "-", "profile": "{}", "missing_skills": "none"}
    )
    assert note.key_points == ["BFS", "DFS"]
    assert note.follow_up_questions[0].answer == "Queue vs stack."


def test_explain_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr("app.utils.cache.CACHE_DIR", str(tmp_path))

    class FakeChain:
        def invoke(self, x, config=None):
            assert x["topic"] == "Graphs"
            return ConceptNote(topic="wrong", explanation="ok", key_points=["a"])

    monkeypatch.setattr(concept_chain, "get_concept_chain", lambda: FakeChain())
    client = TestClient(app)
    body = {"company": "Infosys", "role": "SP", "topic": "Graphs", "round": "Technical",
            "questions": ["Topological sorting"], "profile": {"skills": ["Python"]}}
    r = client.post("/concepts/explain", json=body)
    assert r.status_code == 200
    assert r.json()["topic"] == "Graphs" and r.json()["explanation"] == "ok"

    assert client.post("/concepts/explain", json={**body, "topic": " "}).status_code == 422
