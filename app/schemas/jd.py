from typing import List

from pydantic import BaseModel, Field


class JDAnalysis(BaseModel):
    required_skills: List[str] = Field(default_factory=list, description="Skills the JD asks for")
    matched_skills: List[str] = Field(default_factory=list, description="Required skills the candidate has")
    missing_skills: List[str] = Field(default_factory=list, description="Required skills the candidate lacks")
    key_responsibilities: List[str] = Field(default_factory=list)
