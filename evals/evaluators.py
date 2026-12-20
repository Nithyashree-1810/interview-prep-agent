"""Evaluators for the interview-prep pipeline.

Each evaluator has the signature LangSmith expects, `(inputs, outputs, reference_outputs) -> dict`,
and is a plain function, so the same code runs locally (no account needed) and inside
`langsmith.evaluate(...)`.

Most are deterministic code checks, which makes them free, fast and repeatable: they measure the
failure modes that matter for this app (invented skills, ungrounded questions, wrong skill gaps).
`make_llm_judge` adds an optional LLM-as-judge for the subjective "is this useful?" question.
"""
import re
from typing import Callable, Dict, List

PLAN_CATEGORIES = ["Project Deep-Dive", "Role & Experience", "JD Gap", "Behavioral"]
_STOPWORDS = {
    "the", "and", "for", "are", "you", "your", "what", "how", "why", "with", "that", "this", "from",
    "have", "has", "was", "were", "about", "would", "could", "can", "does", "did", "when", "which",
    "into", "their", "them", "they", "then", "than", "will", "any", "not", "but", "its", "was",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", (text or "").lower())


def _tokens(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9+#]+", (text or "").lower()) if len(w) > 2 and w not in _STOPWORDS}


def _result(key: str, score: float, comment: str = "") -> Dict:
    return {"key": key, "score": round(float(score), 3), "comment": comment}


def _same_skill(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    return bool(na and nb) and (na in nb or nb in na)


def skills_grounded(inputs: dict, outputs: dict, reference_outputs: dict = None) -> Dict:
    """Hallucination check: every skill extracted from the resume must actually appear in it."""
    skills: List[str] = outputs["profile"].get("skills", [])
    if not skills:
        return _result("skills_grounded", 0.0, "no skills extracted")
    resume = _norm(inputs["resume_text"])
    ungrounded = [s for s in skills if _norm(s) not in resume]
    return _result(
        "skills_grounded",
        1 - len(ungrounded) / len(skills),
        f"not found in resume: {ungrounded}" if ungrounded else "all skills grounded",
    )


def jd_gap_f1(inputs: dict, outputs: dict, reference_outputs: dict) -> Dict:
    """Do the reported skill gaps match the gaps a human identified? (F1 of precision and recall)"""
    predicted = outputs["jd_analysis"].get("missing_skills", [])
    expected = reference_outputs["expected_missing_skills"]
    hits_pred = [p for p in predicted if any(_same_skill(p, e) for e in expected)]
    hits_exp = [e for e in expected if any(_same_skill(p, e) for p in predicted)]
    precision = len(hits_pred) / len(predicted) if predicted else 0.0
    recall = len(hits_exp) / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return _result(
        "jd_gap_f1", f1,
        f"precision={precision:.2f} recall={recall:.2f}; missed={[e for e in expected if e not in hits_exp]}",
    )


def company_questions_grounded(inputs: dict, outputs: dict, reference_outputs: dict = None) -> Dict:
    """Faithfulness check: each company-reported question must be supported by the source pages."""
    questions = [q["question"] for q in outputs.get("company_questions", [])]
    if not questions:
        return _result("company_questions_grounded", 0.0, "no company questions extracted")
    page_tokens = [_tokens(p["text"]) for p in inputs.get("pages", [])]
    unsupported = []
    for q in questions:
        qt = _tokens(q)
        best = max((len(qt & pt) / len(qt) for pt in page_tokens), default=0.0) if qt else 0.0
        if best < 0.7:
            unsupported.append(q)
    return _result(
        "company_questions_grounded",
        1 - len(unsupported) / len(questions),
        f"unsupported: {unsupported}" if unsupported else "all questions supported by sources",
    )


def duplicates_merged(inputs: dict, outputs: dict, reference_outputs: dict) -> Dict:
    """Ranking check: questions reported by several pages should be merged into one with frequency > 1."""
    if not reference_outputs.get("expect_merged"):
        return _result("duplicates_merged", 1.0, "not applicable")
    merged = [q for q in outputs.get("company_questions", []) if q.get("frequency", 1) >= 2]
    return _result("duplicates_merged", 1.0 if merged else 0.0, f"{len(merged)} merged question(s)")


def plan_structure(inputs: dict, outputs: dict, reference_outputs: dict = None) -> Dict:
    """Completeness check on the final plan."""
    plan = outputs["plan"]
    cats = {q["category"] for q in plan.get("questions", [])}
    checks = {f"has {c}": c in cats for c in PLAN_CATEGORIES}
    checks["summary present"] = bool(plan.get("summary", "").strip())
    checks["prep plan present"] = bool(plan.get("preparation_plan"))
    checks["at least 10 questions"] = len(plan.get("questions", [])) >= 10
    failed = [name for name, ok in checks.items() if not ok]
    return _result("plan_structure", 1 - len(failed) / len(checks), f"failed: {failed}" if failed else "complete")


def project_questions_personalised(inputs: dict, outputs: dict, reference_outputs: dict = None) -> Dict:
    """Personalisation check: project questions should mention the candidate's own projects or tech."""
    questions = [q["question"] for q in outputs["plan"].get("questions", []) if q["category"] == "Project Deep-Dive"]
    if not questions:
        return _result("project_questions_personalised", 0.0, "no project questions")
    anchors = []
    for project in outputs["profile"].get("projects", []):
        anchors.append(project["name"])
        anchors.extend(project.get("tech_stack", []))
    anchors = [a.lower() for a in anchors if len(a) > 2]
    hits = [q for q in questions if any(a in q.lower() for a in anchors)]
    return _result(
        "project_questions_personalised", len(hits) / len(questions),
        f"{len(hits)}/{len(questions)} reference the candidate's projects or tech",
    )


def plan_generated_ok(inputs: dict, outputs: dict, reference_outputs: dict = None) -> Dict:
    """Reliability check: the LLM plan was produced without falling back to the degraded plan."""
    failed = [n for n in outputs.get("notes", []) if "plan generation failed" in n.lower()]
    return _result("plan_generated_ok", 0.0 if failed else 1.0, failed[0] if failed else "ok")


CODE_EVALUATORS: List[Callable] = [
    skills_grounded,
    jd_gap_f1,
    company_questions_grounded,
    duplicates_merged,
    plan_structure,
    project_questions_personalised,
    plan_generated_ok,
]


def make_llm_judge() -> Callable:
    """Optional LLM-as-judge: rates how useful and specific the plan is for this candidate and JD."""
    from langchain_core.prompts import ChatPromptTemplate
    from pydantic import BaseModel, Field

    from app.chains.base import build_structured_chain
    from app.config import get_llm

    class Verdict(BaseModel):
        score: int = Field(description="1 (useless) to 5 (excellent)")
        reasoning: str = Field(default="", description="One or two sentences")

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "You grade interview-preparation plans. Score 1-5 for how specific and useful the questions "
             "are for THIS candidate and THIS job description: 5 = tailored to the candidate's real projects "
             "and the JD gaps; 3 = reasonable but generic; 1 = irrelevant or invented. Be strict."),
            ("human", "Candidate profile:\n{profile}\n\nJob description:\n{jd}\n\nPlan questions:\n{questions}"),
        ]
    )
    chain = build_structured_chain(prompt, get_llm("main", temperature=0), Verdict, retries=2, name="llm_judge_chain")

    def usefulness_judge(inputs: dict, outputs: dict, reference_outputs: dict = None) -> Dict:
        questions = "\n".join(
            f"- [{q['category']}] {q['question']}" for q in outputs["plan"].get("questions", [])
        )
        verdict = chain.invoke(
            {"profile": str(outputs["profile"])[:3000], "jd": inputs["jd_text"], "questions": questions[:4000]}
        )
        return _result("usefulness_judge", max(1, min(5, verdict.score)) / 5, verdict.reasoning)

    return usefulness_judge
