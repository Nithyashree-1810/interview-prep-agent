from typing import List

from pydantic import BaseModel, Field


class Question(BaseModel):
    category: str = Field(
        description="Company-Reported | Project Deep-Dive | Role & Experience | JD Gap | Behavioral"
    )
    question: str
    topic: str = Field(default="", description="Concept label, 2-4 words (e.g. 'Graph algorithms')")
    round: str = Field(default="General", description="Online Assessment | Technical | Managerial | HR | General")
    why_asked: str = Field(default="")
    answer_tips: str = Field(default="")
    source_url: str = Field(default="", description="Only for company-reported questions")
    frequency: int = Field(default=0, description="Number of sources that reported it, if company-reported")


class InterviewPrep(BaseModel):
    summary: str = Field(default="", description="2-3 sentence overview of the candidate's fit")
    questions: List[Question] = Field(default_factory=list)
    preparation_plan: List[str] = Field(
        default_factory=list, description="Topics to revise, most important first"
    )
