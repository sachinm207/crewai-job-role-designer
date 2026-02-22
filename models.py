"""Output schemas for the job architecture crew."""

from pydantic import BaseModel, Field


# --- Agent 1: Market Research ---

class SalaryRange(BaseModel):
    currency: str = "USD"
    min_annual: int
    max_annual: int
    median_annual: int

class MarketResearchOutput(BaseModel):
    """What the Market Research Analyst produces."""
    job_title: str
    alternative_titles: list[str] = Field(description="Common variations of this role title")
    salary_range: SalaryRange
    market_demand: str = Field(description="High / Medium / Low with brief explanation")
    industry_context: str = Field(description="Where this role is most common and why")
    typical_team_structure: str = Field(description="Who this role reports to and works alongside")
    remote_prevalence: str = Field(description="Remote/hybrid/onsite trends for this role")


# --- Agent 2: Skills Taxonomy ---

class Skill(BaseModel):
    name: str
    importance: str = Field(description="required / preferred / nice-to-have")
    context: str = Field(default="", description="Why this skill matters for the role")

class SkillTaxonomyOutput(BaseModel):
    """Structured skill breakdown from the Skills Analyst."""
    technical_skills: list[Skill]
    soft_skills: list[Skill]
    domain_skills: list[Skill] = Field(description="Industry or function-specific knowledge")
    tools_and_platforms: list[Skill] = Field(description="Specific tools, languages, or platforms")
    certifications: list[Skill] = Field(description="Relevant professional certifications")


# --- Agent 3: Competency Framework ---

class ProficiencyLevel(BaseModel):
    level: str = Field(description="e.g. Junior, Mid, Senior, Lead")
    description: str
    years_experience: str

class Competency(BaseModel):
    name: str
    description: str
    proficiency_levels: list[ProficiencyLevel]
    assessment_methods: list[str] = Field(description="How to evaluate this competency")

class CompetencyFrameworkOutput(BaseModel):
    """Competency framework from the Framework Designer."""
    role_level: str = Field(description="Target seniority for this framework")
    competencies: list[Competency]
    experience_requirements: str
    education_requirements: str


# --- Agent 4: Job Description ---

class JobDescriptionOutput(BaseModel):
    """Final structured JD from the Composer."""
    title: str
    department: str
    summary: str = Field(description="2-3 sentence role overview")
    responsibilities: list[str]
    required_qualifications: list[str]
    preferred_qualifications: list[str]
    competency_requirements: list[str] = Field(
        description="Key competencies with expected proficiency level"
    )
    salary_range: str
    benefits_highlights: list[str]
    growth_path: str = Field(description="Career progression from this role")
    dei_statement: str
    work_arrangement: str = Field(description="Remote / hybrid / onsite details")
