from typing import List

from pydantic import BaseModel, Field


class ProjectInfo(BaseModel):
    name: str = Field(description="Project name")
    tech_stack: List[str] = Field(default_factory=list, description="Technologies used")
    summary: str = Field(default="", description="What the project does, in one or two sentences")


class ResumeProfile(BaseModel):
    skills: List[str] = Field(default_factory=list)
    projects: List[ProjectInfo] = Field(default_factory=list)
    roles: List[str] = Field(default_factory=list, description="Job titles / internships held, with company")
    experience_highlights: List[str] = Field(default_factory=list, description="Key achievements or responsibilities")
