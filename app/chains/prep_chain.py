from app.chains.base import build_structured_chain
from app.config import get_llm
from app.prompts.prep import PREP_PROMPT
from app.schemas import InterviewPrep


def get_prep_chain():
    return build_structured_chain(PREP_PROMPT, get_llm("main", temperature=0.3), InterviewPrep, name="interview_plan_chain")
