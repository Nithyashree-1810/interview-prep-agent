import json
import os
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.chains.concept_chain import explain_concept
from app.config import PROVIDER, resolve_model
from app.graph.workflow import run_workflow, stream_workflow
from app.loaders.resume_loader import load_resume
from app.schemas.concept import ExplainRequest
from app.utils.privacy import redact_pii
from app.utils.tracing import project_name, submit_feedback, tracing_enabled

router = APIRouter()

ALLOWED = {".pdf", ".docx", ".txt"}


class FeedbackRequest(BaseModel):
    run_id: str
    key: str = "user_rating"
    score: float  # 1 = helpful, 0 = not helpful
    comment: str = ""


def _read_resume(resume: UploadFile) -> str:
    """Validate, extract text and mask contact details (they never reach the LLM or the traces)."""
    suffix = Path(resume.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type. Use one of: {', '.join(sorted(ALLOWED))}")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(resume.file, tmp)
        path = tmp.name
    try:
        text = load_resume(path)
    finally:
        os.remove(path)

    if len(text.strip()) < 50:
        raise HTTPException(422, "Could not extract text from the resume (scanned image PDF?).")
    return redact_pii(text)


def _check_fields(jd: str, company: str, role: str) -> None:
    if not jd.strip() or not company.strip() or not role.strip():
        raise HTTPException(422, "jd, company and role are required.")


@router.get("/health")
def health():
    enabled = tracing_enabled()
    return {
        "status": "ok",
        "provider": PROVIDER,
        "main_model": resolve_model("main"),
        "tracing": enabled,
        "langsmith_project": project_name() if enabled else None,
    }


# Sync endpoints on purpose: FastAPI runs them in a threadpool, so blocking LLM calls are fine.
@router.post("/analyze")
def analyze(
    resume: UploadFile = File(...),
    jd: str = Form(...),
    company: str = Form(...),
    role: str = Form(...),
):
    text = _read_resume(resume)
    _check_fields(jd, company, role)
    try:
        return run_workflow(text, jd, company.strip(), role.strip())
    except Exception as exc:
        raise HTTPException(500, f"Analysis failed: {exc}")


@router.post("/analyze/stream")
def analyze_stream(
    resume: UploadFile = File(...),
    jd: str = Form(...),
    company: str = Form(...),
    role: str = Form(...),
):
    """Same as /analyze but streams newline-delimited JSON progress events (start, step..., result)."""
    text = _read_resume(resume)  # validated before streaming starts so errors are normal HTTP errors
    _check_fields(jd, company, role)

    def events():
        try:
            for event in stream_workflow(text, jd, company.strip(), role.strip()):
                yield json.dumps(event) + "\n"
        except Exception as exc:
            yield json.dumps({"event": "error", "detail": f"Analysis failed: {exc}"}) + "\n"

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/concepts/explain")
def explain(req: ExplainRequest):
    """Detailed, experience-aware study note for a single concept (generated on demand)."""
    if not req.topic.strip():
        raise HTTPException(422, "topic is required.")
    try:
        return explain_concept(req)
    except Exception as exc:
        raise HTTPException(500, f"Could not generate the study note: {exc}")


@router.post("/feedback")
def feedback(req: FeedbackRequest):
    """Attach a thumbs up/down to the LangSmith trace of a run (no-op when tracing is off)."""
    try:
        return submit_feedback(req.run_id, req.key, req.score, req.comment)
    except Exception as exc:
        raise HTTPException(500, f"Could not record feedback: {exc}")
