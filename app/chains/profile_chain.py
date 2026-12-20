from app.chains.base import build_structured_chain
from app.config import get_llm
from app.prompts.profile import PROFILE_PROMPT
from app.schemas import ResumeProfile


def get_profile_chain():
    return build_structured_chain(PROFILE_PROMPT, get_llm("main", temperature=0), ResumeProfile, name="parse_resume_chain")
