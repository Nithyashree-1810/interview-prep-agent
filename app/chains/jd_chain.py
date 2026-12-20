from app.chains.base import build_structured_chain
from app.config import get_llm
from app.prompts.jd import JD_PROMPT
from app.schemas import JDAnalysis


def get_jd_chain():
    return build_structured_chain(JD_PROMPT, get_llm("main", temperature=0), JDAnalysis, name="jd_gap_chain")
