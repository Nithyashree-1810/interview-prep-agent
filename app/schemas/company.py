from typing import List

from pydantic import BaseModel, Field


class ExperienceQuestion(BaseModel):
    question: str
    round: str = Field(default="Unknown", description="OA | Technical | HR | Managerial | Unknown")
    topic: str = Field(default="General")
    source_url: str = Field(default="")


class CompanyInsights(BaseModel):
    questions: List[ExperienceQuestion] = Field(default_factory=list)
    interview_process: str = Field(default="", description="Rounds and format, as reported in the text")
    common_topics: List[str] = Field(default_factory=list)


class RankedQuestion(BaseModel):
    question: str
    round: str = "Unknown"
    topic: str = "General"
    frequency: int = 1
    sources: List[str] = Field(default_factory=list)
