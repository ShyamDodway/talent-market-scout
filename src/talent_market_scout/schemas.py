"""Pydantic models: LLM structured outputs and the final brief."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HiringRequest(BaseModel):
    role: str = Field(description="Job title / role being hired, e.g. 'Data Analyst'")
    location: str = Field(description="City, state or country; empty if unknown")
    country: str = Field(default="", description="ISO-2 country code lowercase if known, e.g. 'in','us'")
    seniority: str = ""
    work_mode: str = Field(default="", description="remote | onsite | hybrid | ''")
    currency: str = ""
    notes: str = ""


class ClarityCheck(BaseModel):
    """LLM verdict on whether the request is specific enough to search."""
    is_clear: bool
    reason: str = ""
    questions: list[str] = Field(default_factory=list, description="1-3 short targeted questions if not clear")
    request: HiringRequest


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title variants to search")
    location: str
    country: str = ""
    max_age_days: int = 30
    target_postings: int = 60
    must_match_terms: list[str] = Field(default_factory=list, description="words a relevant title should contain (any)")


class PostingSkills(BaseModel):
    id: str
    relevant: bool = True
    skills: list[str] = Field(default_factory=list)


class BatchExtraction(BaseModel):
    items: list[PostingSkills]


Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class Insight(BaseModel):
    text: str
    confidence: Confidence
    postings_behind: int
    evidence_urls: list[str] = Field(default_factory=list)


class SalaryBand(BaseModel):
    currency: str
    period: str = "year"
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    n_with_salary: int = 0


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: SalaryBand
    top_skills: list[str]
    rationale: str = ""


class HiringOutlook(BaseModel):
    label: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    sources: list[str] = Field(default_factory=list)
    broaden_rounds: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


# What the LLM writes in the final step (numbers stay in code).
class LLMTakeaway(BaseModel):
    fact_id: str
    takeaway: str = Field(description="one sentence of interpretation, no new numbers")


PLACEHOLDERS = {"string", "2-3 sentences", "text", "n/a", "none", "..."}


def _real_text(v: str, min_len: int) -> str:
    v = (v or "").strip()
    if v.lower() in PLACEHOLDERS or len(v) < min_len:
        raise ValueError("placeholder or too short: write real content")
    return v


class LLMBrief(BaseModel):
    summary: str
    takeaways: list[LLMTakeaway] = Field(default_factory=list)
    suggested_job_title: str
    top_skills: list[str]
    rationale: str
    outlook: Outlook
    outlook_reason: str

    @field_validator("summary")
    @classmethod
    def _s(cls, v): return _real_text(v, 40)

    @field_validator("suggested_job_title")
    @classmethod
    def _t(cls, v): return _real_text(v, 3)

    @field_validator("rationale", "outlook_reason")
    @classmethod
    def _r(cls, v): return _real_text(v, 10)
