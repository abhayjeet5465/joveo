"""Pydantic models: what the LLM must return, and the final brief."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
# The fourth value is used only when zero postings were found: no evidence, so no verdict.
Outlook = Literal["Favourable", "Competitive", "Hard to fill", "Not enough evidence"]
# Countries the Adzuna API covers.
Country = Literal["in", "us", "gb", "ca", "au", "de", "fr", "nl", "sg", "za", "br", "it", "es", "pl", "nz", "at", "be", "ch", "mx"]


class HiringRequest(BaseModel):
    role: str = Field(description="The specific job role to research, e.g. 'Software Engineer'")
    location: str = Field(description="City, region or country to research")
    seniority: Optional[str] = None
    work_mode: Optional[str] = Field(None, description="remote, hybrid or on-site, if stated")
    currency: Optional[str] = Field(None, description="Currency the user asked for, if stated")


class ClarityCheck(BaseModel):
    """LLM output of the check_clarity node."""
    request: HiringRequest = Field(description="Best current reading of the request")
    is_clear: bool = Field(description="True if a job search can start without asking the user anything")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions, only if not clear")
    assumptions: list[str] = Field(default_factory=list, description="Anything you decided without the user saying it")


class SearchPlan(BaseModel):
    """LLM output of the plan node. The extra_* and wider_* fields are used only when broadening."""
    titles: list[str] = Field(description="2-3 job titles employers actually use for this role", min_length=1, max_length=3)
    extra_titles: list[str] = Field(description="2-3 looser, adjacent titles, used only if too few postings are found", max_length=3)
    location: str = Field(description="Search location, a city or region name")
    wider_location: str = Field(description="A wider area (state or region) around the location, or '' for the whole country")
    country: Country = Field(description="Two-letter country code of the location")
    max_days_old: int = Field(45, description="Only postings newer than this many days")
    target: int = Field(50, description="How many postings we would like")


class PostingExtraction(BaseModel):
    id: str = Field(description="The posting id exactly as given")
    relevant: bool = Field(description="False if the posting is clearly a different profession from the requested role")
    skills: list[str] = Field(description="Skills, tools and qualifications named in the posting text, in canonical spelling. Empty if none are named.")


class BatchExtraction(BaseModel):
    """LLM output of the analyse_batch node."""
    items: list[PostingExtraction]


class Implication(BaseModel):
    key: str = Field(description="The fact key exactly as given")
    so_what: str = Field(description="One sentence: what this means for the hiring team. No numbers that are not in the fact.")


class BriefDraft(BaseModel):
    """LLM output of the write_brief node: wording only. Numbers come from code."""
    summary: str = Field(description="2-3 sentences on the market for this role and location, using only numbers from the facts")
    suggested_job_title: str = Field(description="The job title to advertise, chosen from the titles seen in postings")
    outlook_reason: str = Field(description="One line explaining the given hiring outlook, using the given signals")
    implications: list[Implication]


class Insight(BaseModel):
    finding: str
    so_what: str = ""
    confidence: Confidence
    postings_count: int = Field(description="Number of postings behind this finding")
    evidence: list[str] = Field(description="Links to some of the postings behind this finding")


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    searches_run: list[str]
    broadening_retries: int
    postings_fetched: int
    postings_analysed: int
    assumptions: list[str]
    errors: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    outlook_reason: str
    run_notes: RunNotes
