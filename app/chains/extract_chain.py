from app.chains.base import build_structured_chain
from app.config import get_llm
from app.prompts.extract import EXTRACT_PROMPT
from app.schemas import CompanyInsights


def get_extract_chain():
    # Cheaper/faster model for bulk extraction; no extra retry layer (the JSON fallback is the retry)
    return build_structured_chain(
        EXTRACT_PROMPT, get_llm("fast", temperature=0), CompanyInsights, retries=1,
        name="extract_questions_chain",
    )
