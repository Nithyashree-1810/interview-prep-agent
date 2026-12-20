import json

from app.chains.base import build_structured_chain
from app.config import get_llm
from app.prompts.concept import CONCEPT_PROMPT
from app.schemas.concept import ConceptNote, ExplainRequest
from app.utils.cache import cached


def get_concept_chain():
    return build_structured_chain(CONCEPT_PROMPT, get_llm("main", temperature=0.3), ConceptNote, name="concept_note_chain")


def explain_concept(req: ExplainRequest) -> dict:
    """Generate (or fetch from cache) a detailed, personalised study note for one concept."""
    key = json.dumps(
        [req.company, req.role, req.topic, req.round, req.questions[:6], req.profile],
        sort_keys=True,
        default=str,
    )

    def produce():
        note = get_concept_chain().invoke(
            {
                "company": req.company or "the target company",
                "role": req.role or "the target role",
                "round": req.round,
                "topic": req.topic,
                "questions": "\n".join(f"- {q}" for q in req.questions[:6]) or "- (none)",
                "profile": json.dumps(req.profile, default=str)[:4000],
                "missing_skills": ", ".join(req.missing_skills) or "none",
            },
            config={
                "run_name": "explain_concept",
                "tags": ["interview-prep", "concept-note"],
                "metadata": {"topic": req.topic, "round": req.round, "company": req.company},
            },
        )
        note.topic = req.topic
        return note.model_dump()

    return cached("concepts", key, produce)
