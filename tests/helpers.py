"""Shared fakes so pipeline tests need no network and no API keys."""
from app.graph import nodes, workflow
from app.schemas import (
    CompanyInsights,
    ExperienceQuestion,
    InterviewPrep,
    JDAnalysis,
    Question,
    ResumeProfile,
)


class Fake:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def invoke(self, x, config=None):
        self.calls += 1
        return self.fn(x)

    def batch(self, xs, **kwargs):
        return [self.invoke(x) for x in xs]


class FakeEmb:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


def patch_pipeline(monkeypatch, extract=None, pages=None):
    """Replace every LLM chain (and optionally web research) with deterministic fakes."""
    extract = extract or Fake(
        lambda x: CompanyInsights(questions=[ExperienceQuestion(question="Explain REST?", round="Technical")])
    )
    monkeypatch.setattr(nodes, "get_profile_chain", lambda: Fake(lambda x: ResumeProfile(skills=["Python"])))
    monkeypatch.setattr(nodes, "get_jd_chain", lambda: Fake(lambda x: JDAnalysis(missing_skills=["Docker"])))
    monkeypatch.setattr(nodes, "get_extract_chain", lambda: extract)
    monkeypatch.setattr(
        nodes,
        "get_prep_chain",
        lambda: Fake(lambda x: InterviewPrep(questions=[Question(category="JD Gap", question="Docker?")])),
    )
    if pages is not None:
        monkeypatch.setattr(nodes, "fetch_pages", lambda c, r: pages)
    monkeypatch.setattr("app.research.ranker.get_embeddings", lambda: FakeEmb())
    workflow.get_graph.cache_clear()
    return extract


PAGE = {"url": "https://x.example", "text": "Round 1: they asked me: Explain REST?"}
