"""One function per pipeline step. Business logic lives in chains/ and research/."""
import json

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chains.extract_chain import get_extract_chain
from app.chains.jd_chain import get_jd_chain
from app.chains.prep_chain import get_prep_chain
from app.chains.profile_chain import get_profile_chain
from app.config import (
    CHUNK_SIZE,
    MAX_CHUNKS,
    MAX_CONCURRENCY,
    MAX_JD_CHARS,
    MAX_PLAN_QUESTIONS,
    MAX_RESUME_CHARS,
    PROVIDER,
    resolve_model,
)
from app.graph.state import AgentState
from app.prompts.extract import EXTRACT_PROMPT_VERSION
from app.research.ranker import rank_questions
from app.research.search import fetch_pages
from app.schemas import CompanyInsights, InterviewPrep, Question
from app.utils.cache import cache_get, cache_set
from app.utils.logger import get_logger
from app.utils.rounds import normalize_round, round_for_category

log = get_logger(__name__)

_RELEVANCE_HINTS = ("asked", "question", "round", "interview")


def parse_resume_node(state: AgentState) -> dict:
    profile = get_profile_chain().invoke({"resume": state["resume_text"][:MAX_RESUME_CHARS]})
    return {"profile": profile}


def analyze_jd_node(state: AgentState) -> dict:
    result = get_jd_chain().invoke(
        {
            "profile": state["profile"].model_dump_json(),
            "jd": state["jd_text"][:MAX_JD_CHARS],
        }
    )
    return {"jd_analysis": result}


def research_company_node(state: AgentState) -> dict:
    if "raw_pages" in state:  # pages supplied by the caller (offline evaluation): skip the web
        return {"notes": []}
    try:
        pages = fetch_pages(state["company"], state["role"])
    except Exception as exc:  # research is best-effort; never kill the whole run
        log.warning("Company research failed: %s", exc)
        return {"raw_pages": [], "notes": [f"Company research failed: {exc}"]}
    notes = [] if pages else [
        "No interview-experience pages could be fetched; questions are based on resume and JD only."
    ]
    return {"raw_pages": pages, "notes": notes}


def _extract_key(text: str) -> str:
    return f"{PROVIDER}|{resolve_model('fast')}|{EXTRACT_PROMPT_VERSION}|{text}"


def _extract_with_cache(chunks: list):
    """Extract questions per chunk, re-using cached results so re-runs skip the LLM entirely."""
    results = [None] * len(chunks)
    misses = []
    for i, chunk in enumerate(chunks):
        hit = cache_get("extract", _extract_key(chunk["text"]))
        if hit is not None:
            results[i] = CompanyInsights.model_validate(hit)
        else:
            misses.append(i)

    if misses:
        fresh = get_extract_chain().batch(
            [chunks[i] for i in misses],
            config={"max_concurrency": MAX_CONCURRENCY},
            return_exceptions=True,
        )
        for i, res in zip(misses, fresh):
            results[i] = res
            if not isinstance(res, Exception):
                cache_set("extract", _extract_key(chunks[i]["text"]), res.model_dump())

    log.info("Extraction: %d chunks, %d from cache", len(chunks), len(chunks) - len(misses))
    return results


def extract_questions_node(state: AgentState) -> dict:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=200)
    chunks = []
    for page in state.get("raw_pages", []):
        for piece in splitter.split_text(page["text"]):
            lowered = piece.lower()
            if any(hint in lowered for hint in _RELEVANCE_HINTS):
                chunks.append({"url": page["url"], "text": piece})
    chunks = chunks[:MAX_CHUNKS]  # protect free-tier quota

    if not chunks:
        return {"company_questions": [], "process": ""}

    results = _extract_with_cache(chunks)

    questions, processes = [], []
    for chunk, res in zip(chunks, results):
        if isinstance(res, Exception):
            log.warning("Chunk extraction failed (skipped): %s", str(res)[:300])
            continue
        for q in res.questions:
            if q.question.strip():
                q.source_url = chunk["url"]  # trust our URL, not the model's
                q.round = normalize_round(q.round)
                questions.append(q)
        if res.interview_process and res.interview_process not in processes:
            processes.append(res.interview_process)

    return {"company_questions": questions, "process": " | ".join(processes[:3])}


def rank_questions_node(state: AgentState) -> dict:
    ranked = rank_questions(state.get("company_questions", []))
    return {"ranked_questions": ranked}


def _company_question_cards(ranked) -> list:
    """Company-reported questions come straight from the ranked data (exact text, real sources)."""
    cards = []
    for r in ranked:
        cards.append(
            Question(
                category="Company-Reported",
                question=r.question,
                topic=r.topic,
                round=r.round,
                why_asked=f"Reported by candidates ({r.round} round, topic: {r.topic}).",
                answer_tips="",
                source_url=r.sources[0] if r.sources else "",
                frequency=r.frequency,
            )
        )
    return cards


def generate_plan_node(state: AgentState) -> dict:
    ranked = state.get("ranked_questions", [])[:MAX_PLAN_QUESTIONS]
    company_cards = _company_question_cards(ranked)
    compact = [{"question": r.question, "topic": r.topic, "round": r.round} for r in ranked]

    try:
        plan = get_prep_chain().invoke(
            {
                "company": state["company"],
                "role": state["role"],
                "profile": state["profile"].model_dump_json(),
                "jd_analysis": state["jd_analysis"].model_dump_json(),
                "process": state.get("process") or "Not found",
                "company_questions": json.dumps(compact),
                "jd": state["jd_text"][:MAX_JD_CHARS],
            }
        )
        for q in plan.questions:  # best-guess round for questions about the candidate's own resume
            q.round = round_for_category(q.category)
        plan.questions = company_cards + plan.questions
        return {"final_plan": plan}
    except Exception as exc:
        # Never lose the research just because the final LLM call failed
        log.warning("Plan generation failed, returning fallback: %s", str(exc)[:300])
        missing = state["jd_analysis"].missing_skills
        fallback = InterviewPrep(
            summary="The personalised questions could not be generated this time (model error). "
            "Showing company-reported questions and skill gaps instead; try again in a minute.",
            questions=company_cards,
            preparation_plan=[f"Learn/revise: {skill}" for skill in missing[:8]],
        )
        return {
            "final_plan": fallback,
            "notes": [f"Final plan generation failed after retries: {str(exc)[:200]}"],
        }
