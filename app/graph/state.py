import operator
from typing import Annotated, Dict, List, TypedDict

from app.schemas import (
    ExperienceQuestion,
    InterviewPrep,
    JDAnalysis,
    RankedQuestion,
    ResumeProfile,
)


class AgentState(TypedDict, total=False):
    # inputs
    resume_text: str
    jd_text: str
    company: str
    role: str
    # intermediate
    profile: ResumeProfile
    jd_analysis: JDAnalysis
    raw_pages: List[Dict[str, str]]
    company_questions: List[ExperienceQuestion]
    process: str
    ranked_questions: List[RankedQuestion]
    # output
    final_plan: InterviewPrep
    # warnings/info from any node (parallel-safe)
    notes: Annotated[List[str], operator.add]
