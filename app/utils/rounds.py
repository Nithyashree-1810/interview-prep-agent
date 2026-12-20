"""Interview-round helpers: normalise free-text rounds and guess a round for generated questions."""
import re

ROUND_ORDER = ["Online Assessment", "Technical", "Managerial", "HR", "General"]

# Best-guess round for the questions the LLM writes about the candidate's own resume.
CATEGORY_ROUND = {
    "company-reported": "General",
    "project deep-dive": "Technical",
    "jd gap": "Technical",
    "role & experience": "Managerial",
    "behavioral": "HR",
}


def normalize_round(value) -> str:
    """Map free text like 'Tech round 1', 'OA', 'HR interview' to one of ROUND_ORDER."""
    text = (value or "").lower()
    if re.search(r"\boa\b|online|assessment|aptitude|coding test", text):
        return "Online Assessment"
    if re.search(r"tech|coding|dsa|programming|system design", text):
        return "Technical"
    if re.search(r"manage|director|\bhm\b", text):
        return "Managerial"
    if re.search(r"\bhr\b|human resource|behaviou?r", text):
        return "HR"
    return "General"


def round_for_category(category) -> str:
    return CATEGORY_ROUND.get((category or "").strip().lower(), "General")
