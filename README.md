# AI-Powered Job Architecture System

A 4-agent crewAI pipeline that turns a job title into a structured, market-informed job description — backed by skill taxonomies and competency frameworks.

Built on **Amazon Bedrock** (Nova Pro) as the LLM provider.

## How It Works

1. **Market Research Analyst** — benchmarks salary, demand, and industry positioning
2. **Skills Taxonomy Analyst** — maps technical, soft, domain, and tool skills with importance levels
3. **Competency Framework Designer** — defines proficiency tiers (junior → lead) with assessment methods
4. **Job Description Composer** — synthesizes everything into a structured, bias-aware JD

Each agent passes its output as context to the next. All outputs are validated through Pydantic schemas, so the final result is structured JSON — not free-form text.

## Project Structure

```
├── models.py                      # Pydantic output schemas
├── 01_baseline_single_prompt.py   # Single-prompt JD (for comparison)
├── 02_job_architecture_crew.py    # Full 4-agent crew
├── requirements.txt
├── .env                           # AWS_DEFAULT_REGION, MODEL
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```
AWS_DEFAULT_REGION=us-east-1
MODEL=bedrock/amazon.nova-pro-v1:0
```

You'll need AWS credentials configured (`aws configure` or environment variables) with Bedrock access in us-east-1. Enable the Nova Pro model in the Bedrock console if you haven't already.

## Usage

Run the baseline (single prompt, no agents):

```bash
python 01_baseline_single_prompt.py
```

Run the full crew:

```bash
python 02_job_architecture_crew.py "Senior ML Engineer"
```

Pass any job title as an argument:

```bash
python 02_job_architecture_crew.py "HR Business Partner"
python 02_job_architecture_crew.py "DevOps Team Lead"
```

## Sample Output

The crew produces structured JSON with fields like:

```json
{
  "title": "Senior ML Engineer",
  "department": "Data Science",
  "summary": "...",
  "responsibilities": ["..."],
  "required_qualifications": ["..."],
  "preferred_qualifications": ["..."],
  "competency_requirements": ["..."],
  "salary_range": "USD 120,000 - USD 200,000",
  "growth_path": "...",
  "dei_statement": "...",
  "work_arrangement": "..."
}
```

## Cost

Running the full tutorial costs under $0.15 — the baseline is ~$0.002, and each crew run is ~$0.07.
