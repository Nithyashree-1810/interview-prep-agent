from typing import List

from pydantic import BaseModel, Field


class FollowUp(BaseModel):
    question: str
    answer: str = Field(default="", description="Short model answer")


class ConceptNote(BaseModel):
    topic: str
    why_it_matters: str = Field(default="", description="1-2 sentences on why interviewers ask about it")
    explanation: str = Field(default="", description="6-10 sentence plain-language explanation, basics to depth")
    key_points: List[str] = Field(default_factory=list)
    example: str = Field(default="", description="Small worked example or short code snippet")
    tie_to_your_experience: str = Field(
        default="", description="How the concept connects to the candidate's real projects/roles"
    )
    sample_answer: str = Field(default="", description="~45 second spoken answer in first person")
    follow_up_questions: List[FollowUp] = Field(default_factory=list)
    common_mistakes: List[str] = Field(default_factory=list)
    revision_checklist: List[str] = Field(default_factory=list)


class ExplainRequest(BaseModel):
    company: str = ""
    role: str = ""
    topic: str
    round: str = "General"
    questions: List[str] = Field(default_factory=list)
    profile: dict = Field(default_factory=dict)
    missing_skills: List[str] = Field(default_factory=list)
