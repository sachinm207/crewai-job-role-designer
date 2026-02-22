"""
4-agent job architecture crew.

Takes a job title and produces a structured job description
backed by market research, a skill taxonomy, and a competency framework.
Each agent builds on the previous agent's output.
"""

import sys
import time
import json
from crewai import Agent, Task, Crew, Process, LLM
from models import (
    MarketResearchOutput,
    SkillTaxonomyOutput,
    CompetencyFrameworkOutput,
    JobDescriptionOutput,
)

# --- LLM setup ---

llm = LLM(model="bedrock/amazon.nova-pro-v1:0", temperature=0.7)

# --- Agents ---

market_researcher = Agent(
    role="Market Research Analyst",
    goal="Research market positioning, salary benchmarks, and industry demand for a given job title",
    backstory=(
        "You spent a decade at Mercer and Radford running compensation surveys "
        "and labor market analyses for Fortune 500 companies. You know how to "
        "benchmark roles across industries and geographies."
    ),
    llm=llm,
    verbose=True,
)

skills_analyst = Agent(
    role="Skills Taxonomy Analyst",
    goal="Map all required skills into a structured taxonomy with importance levels",
    backstory=(
        "Former head of skills architecture at LinkedIn, you built the skill "
        "ontology that powers their talent intelligence platform. You think in "
        "taxonomies — technical, soft, domain, tools, certifications — and always "
        "tag each skill with how critical it really is."
    ),
    llm=llm,
    verbose=True,
)

competency_designer = Agent(
    role="Competency Framework Designer",
    goal="Define proficiency levels and assessment criteria for each core competency",
    backstory=(
        "You designed competency models for Deloitte's human capital practice. "
        "Your frameworks map every competency from junior to principal level with "
        "concrete behavioral indicators and practical assessment methods."
    ),
    llm=llm,
    verbose=True,
)

jd_composer = Agent(
    role="Job Description Composer",
    goal="Synthesize all research into a polished, structured, bias-aware job description",
    backstory=(
        "You write job descriptions for a living — currently at a top HR-tech "
        "startup. You know what makes candidates click Apply: clear language, "
        "no jargon walls, honest requirements, and inclusive framing. You always "
        "separate must-haves from nice-to-haves because inflated requirements "
        "drive away qualified candidates."
    ),
    llm=llm,
    verbose=True,
)

# --- Tasks (sequential, each builds on the last) ---

def build_tasks(role_title: str) -> list[Task]:
    t1 = Task(
        description=(
            f"Research the market landscape for the '{role_title}' role. "
            f"Provide salary benchmarks (USD), demand level, common alternative titles, "
            f"typical team structure, industry context, and remote work trends. "
            f"Base your analysis on current market conditions."
        ),
        expected_output="Market research report with salary data, demand analysis, and industry positioning",
        agent=market_researcher,
        output_pydantic=MarketResearchOutput,
    )

    t2 = Task(
        description=(
            f"Using the market research provided, build a complete skill taxonomy for "
            f"the '{role_title}' role. Categorize skills into: technical, soft, domain, "
            f"tools/platforms, and certifications. Mark each as required, preferred, "
            f"or nice-to-have. Add brief context for why each skill matters."
        ),
        expected_output="Structured skill taxonomy with importance levels and context",
        agent=skills_analyst,
        output_pydantic=SkillTaxonomyOutput,
        context=[t1],
    )

    t3 = Task(
        description=(
            f"Using the market research and skill taxonomy, design a competency "
            f"framework for the '{role_title}' role. Define 4-6 core competencies, "
            f"each with proficiency levels from junior to lead/principal. Include "
            f"concrete assessment methods for each competency."
        ),
        expected_output="Competency framework with proficiency levels and assessment criteria",
        agent=competency_designer,
        output_pydantic=CompetencyFrameworkOutput,
        context=[t1, t2],
    )

    t4 = Task(
        description=(
            f"Synthesize all the research, skills, and competency data into a final "
            f"job description for the '{role_title}' role. The JD must be:\n"
            f"- Clear and jargon-free\n"
            f"- Bias-aware (avoid gendered language, unnecessary requirements)\n"
            f"- Structured with separate required vs preferred qualifications\n"
            f"- Include salary range from the market research\n"
            f"- Include a growth path and DEI commitment statement"
        ),
        expected_output="Complete, structured job description ready for posting",
        agent=jd_composer,
        output_pydantic=JobDescriptionOutput,
        context=[t1, t2, t3],
    )

    return [t1, t2, t3, t4]


def run_crew(role_title: str):
    tasks = build_tasks(role_title)

    crew = Crew(
        agents=[market_researcher, skills_analyst, competency_designer, jd_composer],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )

    print(f"\n{'='*60}")
    print(f"  Job Architecture Crew — {role_title}")
    print(f"{'='*60}\n")

    start = time.time()
    result = crew.kickoff()
    elapsed = time.time() - start

    # Print structured output
    print(f"\n{'='*60}")
    print("  FINAL STRUCTURED OUTPUT")
    print(f"{'='*60}\n")

    if result.pydantic:
        print(json.dumps(result.pydantic.model_dump(), indent=2))
    else:
        print(result.raw)

    # Metrics
    usage = result.token_usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0
    total_tokens = usage.total_tokens if usage else 0

    cost = (input_tokens / 1000 * 0.0008) + (output_tokens / 1000 * 0.0032)

    print(f"\n{'-'*60}")
    print(f"Latency:        {elapsed:.1f}s")
    print(f"Input tokens:   {input_tokens:,}")
    print(f"Output tokens:  {output_tokens:,}")
    print(f"Total tokens:   {total_tokens:,}")
    print(f"Est. cost:      ${cost:.4f}")
    print(f"{'-'*60}")

    return result


if __name__ == "__main__":
    title = sys.argv[1] if len(sys.argv) > 1 else "Senior ML Engineer"
    run_crew(title)
