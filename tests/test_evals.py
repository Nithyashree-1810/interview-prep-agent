import json

from evals.evaluators import CODE_EVALUATORS, skills_grounded, company_questions_grounded, jd_gap_f1
from evals.run_eval import load_examples, run_local, summarise
from tests.helpers import patch_pipeline

EXAMPLES = load_examples()


def test_dataset_is_well_formed():
    assert len(EXAMPLES) >= 3
    for ex in EXAMPLES:
        assert {"resume_text", "jd_text", "company", "role", "pages"} <= set(ex["inputs"])
        assert ex["reference"]["expected_missing_skills"]


def test_evaluators_catch_hallucinations():
    inp = EXAMPLES[0]["inputs"]
    bad = {"profile": {"skills": ["Python", "Kubernetes"]},
           "company_questions": [{"question": "Explain quantum entanglement in photons"}]}
    assert skills_grounded(inp, bad)["score"] == 0.5
    assert company_questions_grounded(inp, bad)["score"] == 0.0


def test_jd_gap_f1_handles_wording_differences():
    out = {"jd_analysis": {"missing_skills": ["CI/CD pipelines", "Kubernetes", "Azure"]}}
    ref = {"expected_missing_skills": ["Kubernetes", "CI/CD"]}
    res = jd_gap_f1({}, out, ref)
    assert 0.7 < res["score"] < 0.9  # precision 2/3, recall 1


def test_local_run_scores_every_example_with_every_evaluator(monkeypatch):
    patch_pipeline(monkeypatch)
    rows = run_local(EXAMPLES[:2], CODE_EVALUATORS)
    assert len(rows) == 2
    for row in rows:
        assert row["error"] is None
        assert set(row["scores"]) == {f.__name__ for f in CODE_EVALUATORS}
        assert all(0.0 <= s <= 1.0 for s in row["scores"].values())
    assert set(summarise(rows)) == {f.__name__ for f in CODE_EVALUATORS}
    json.dumps(rows)  # results must be serialisable for saving


def test_crashed_pipeline_scores_zero(monkeypatch):
    from app.graph import nodes
    from tests.helpers import Fake

    patch_pipeline(monkeypatch)

    def boom(_):
        raise RuntimeError("down")

    monkeypatch.setattr(nodes, "get_profile_chain", lambda: Fake(boom))
    rows = run_local(EXAMPLES[:1], CODE_EVALUATORS)
    assert rows[0]["error"] and all(s == 0.0 for s in rows[0]["scores"].values())
