"""LangGraph wiring.

START ─┬─► parse_resume ─► analyze_jd ───────────────┐
       └─► research_company ─► extract ─► rank ──────┴─► generate_plan ─► END

The two branches run in parallel; generate_plan waits for both.
"""
import time
import uuid
from functools import lru_cache
from typing import Iterator, List, Optional

from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    analyze_jd_node,
    extract_questions_node,
    generate_plan_node,
    parse_resume_node,
    rank_questions_node,
    research_company_node,
)
from app.graph.state import AgentState
from app.utils.tracing import run_config, tracing_enabled

NODE_LABELS = {
    "parse_resume": "Read your resume",
    "analyze_jd": "Compared your profile with the job description",
    "research_company": "Researched interview experiences online",
    "extract_questions": "Extracted the questions candidates were asked",
    "rank_questions": "Merged duplicates and ranked questions",
    "generate_plan": "Wrote your personalised plan",
}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("parse_resume", parse_resume_node)
    g.add_node("analyze_jd", analyze_jd_node)
    g.add_node("research_company", research_company_node)
    g.add_node("extract_questions", extract_questions_node)
    g.add_node("rank_questions", rank_questions_node)
    g.add_node("generate_plan", generate_plan_node)

    g.add_edge(START, "parse_resume")
    g.add_edge(START, "research_company")
    g.add_edge("parse_resume", "analyze_jd")
    g.add_edge("research_company", "extract_questions")
    g.add_edge("extract_questions", "rank_questions")
    g.add_edge(["analyze_jd", "rank_questions"], "generate_plan")  # waits for both branches
    g.add_edge("generate_plan", END)
    return g.compile()


@lru_cache(maxsize=1)
def get_graph():
    return build_graph()


def _initial_state(resume_text, jd_text, company, role, pages: Optional[List[dict]]) -> dict:
    state = {
        "resume_text": resume_text,
        "jd_text": jd_text,
        "company": company,
        "role": role,
        "notes": [],
    }
    if pages is not None:  # caller supplies the "web" pages (used by offline evaluation)
        state["raw_pages"] = pages
    return state


def _format_result(state: dict, run_id: uuid.UUID, elapsed: float) -> dict:
    return {
        "run_id": str(run_id),
        "tracing": tracing_enabled(),
        "elapsed_seconds": round(elapsed, 1),
        "company": state["company"],
        "role": state["role"],
        "profile": state["profile"].model_dump(),
        "jd_analysis": state["jd_analysis"].model_dump(),
        "company_questions": [q.model_dump() for q in state.get("ranked_questions", [])],
        "interview_process": state.get("process", ""),
        "plan": state["final_plan"].model_dump(),
        "notes": state.get("notes", []),
    }


def _step_detail(node: str, update: dict) -> str:
    """Short, human-readable summary of what a node just produced."""
    try:
        if node == "parse_resume":
            p = update["profile"]
            return f"{len(p.skills)} skills, {len(p.projects)} projects"
        if node == "analyze_jd":
            return f"{len(update['jd_analysis'].missing_skills)} skill gaps"
        if node == "research_company":
            return f"{len(update.get('raw_pages', []))} pages fetched"
        if node == "extract_questions":
            return f"{len(update.get('company_questions', []))} questions found"
        if node == "rank_questions":
            return f"{len(update.get('ranked_questions', []))} unique questions"
        if node == "generate_plan":
            return f"{len(update['final_plan'].questions)} questions in the plan"
    except Exception:
        pass
    return ""


def run_workflow(
    resume_text: str, jd_text: str, company: str, role: str, pages: Optional[List[dict]] = None
) -> dict:
    run_id = uuid.uuid4()
    started = time.perf_counter()
    state = get_graph().invoke(
        _initial_state(resume_text, jd_text, company, role, pages),
        config=run_config(company, role, run_id),
    )
    return _format_result(state, run_id, time.perf_counter() - started)


def stream_workflow(
    resume_text: str, jd_text: str, company: str, role: str, pages: Optional[List[dict]] = None
) -> Iterator[dict]:
    """Yield progress events as each LangGraph node finishes, then the final result."""
    run_id = uuid.uuid4()
    started = time.perf_counter()
    yield {"event": "start", "run_id": str(run_id), "tracing": tracing_enabled()}

    final_state = None
    for mode, chunk in get_graph().stream(
        _initial_state(resume_text, jd_text, company, role, pages),
        config=run_config(company, role, run_id),
        stream_mode=["updates", "values"],
    ):
        if mode == "updates":
            for node, update in chunk.items():
                if node in NODE_LABELS:
                    yield {
                        "event": "step",
                        "node": node,
                        "label": NODE_LABELS[node],
                        "detail": _step_detail(node, update or {}),
                        "elapsed": round(time.perf_counter() - started, 1),
                    }
        else:
            final_state = chunk

    yield {"event": "result", "data": _format_result(final_state, run_id, time.perf_counter() - started)}
