# Beginner Walkthrough: AI-Powered Job Architecture System

This document explains every part of the project step by step, assuming no prior experience with crewAI, Amazon Bedrock, or Pydantic. If you can write basic Python, you can follow this.

---

## What Does This Project Do?

It takes a **job title** (like "Senior ML Engineer") and produces a **complete, structured job description** — not just a wall of text, but organized JSON with salary data, categorized skills, competency levels, and more.

It does this using **4 AI agents** that work in sequence, each one specializing in a different part of the job description. Think of it like an assembly line where each worker adds their expertise before passing it to the next.

### Why Not Just Ask ChatGPT?

You could ask a single AI prompt to write a job description. The project includes a baseline script (`01_baseline_single_prompt.py`) that does exactly that. The result is generic — flat text, guessed salary, no skill categorization, no competency levels.

The 4-agent approach produces structured output where:
- Skills are tagged as required / preferred / nice-to-have
- Salary comes with min / max / median backed by market context
- Competencies have proficiency levels (junior → lead) with assessment methods
- The final JD is JSON that a system (ATS, HRIS) can parse — not just text for humans

---

## The Tech Stack (What Each Tool Does)

| Tool | What It Is | Why We Use It |
|------|-----------|---------------|
| **Python** | Programming language | Runs everything |
| **crewAI** | Framework for building multi-agent AI systems | Lets us define agents, give them roles, chain their tasks |
| **Amazon Bedrock** | AWS service that hosts AI models | We use it to run the Nova Pro LLM (the "brain" behind each agent) |
| **boto3** | AWS SDK for Python | Talks to Bedrock's API |
| **Pydantic** | Data validation library | Forces AI output into a strict JSON structure instead of free text |
| **litellm** | LLM routing library (used internally by crewAI) | Routes our requests to Bedrock — we don't call it directly |

---

## Project Files Explained

```
├── models.py                      # Defines the JSON structure each agent must output
├── 01_baseline_single_prompt.py   # Single prompt → job description (for comparison)
├── 02_job_architecture_crew.py    # The main 4-agent pipeline
├── requirements.txt               # Python packages to install
├── .env                           # Configuration (AWS region, model name)
└── .gitignore                     # Files Git should ignore
```

---

## File-by-File Breakdown

### 1. `models.py` — The Output Schemas

**What it does:** Defines the exact JSON structure that each agent must produce. Without this, agents would return unstructured text that's hard to use programmatically.

**Key concept — Pydantic BaseModel:**

```python
class SalaryRange(BaseModel):
    currency: str = "USD"
    min_annual: int
    max_annual: int
    median_annual: int
```

This says: "A salary range MUST have a currency (defaults to USD), a minimum, maximum, and median — all as integers." If the AI tries to return something that doesn't match (like putting text where a number should be), Pydantic rejects it.

**Key concept — Field descriptions:**

```python
market_demand: str = Field(description="High / Medium / Low with brief explanation")
```

The `description` serves two purposes:
1. Documents the code for developers reading it
2. Gets injected into the AI prompt — telling the LLM exactly what to put in this field

**The four output schemas:**

| Schema | Agent | What It Contains |
|--------|-------|-----------------|
| `MarketResearchOutput` | Market Research Analyst | Job title, alternative titles, salary range, demand level, industry context, team structure, remote trends |
| `SkillTaxonomyOutput` | Skills Taxonomy Analyst | Technical skills, soft skills, domain skills, tools/platforms, certifications — each tagged with importance level |
| `CompetencyFrameworkOutput` | Competency Framework Designer | Core competencies, each with proficiency levels (junior → lead) and assessment methods |
| `JobDescriptionOutput` | Job Description Composer | Final JD with title, summary, responsibilities, required/preferred qualifications, salary, benefits, growth path, DEI statement |

**How they connect:** Each schema is used as `output_pydantic` on its corresponding task. crewAI takes the schema, tells the LLM "your output must be valid JSON matching this structure", and validates the response.

---

### 2. `01_baseline_single_prompt.py` — The Baseline

**What it does:** Sends one prompt to Nova Pro asking for a job description. No agents, no structure. This is the "control" to compare against the 4-agent crew.

**Line by line:**

```python
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
```
Creates a connection to Amazon Bedrock's runtime API in the us-east-1 region. This is the service that actually runs the AI model.

```python
MODEL_ID = "amazon.nova-pro-v1:0"
```
The specific AI model we're using. Nova Pro is Amazon's mid-tier model — capable enough for this task, cheaper than Claude.

```python
resp = bedrock.converse(
    modelId=MODEL_ID,
    messages=[{"role": "user", "content": [{"text": prompt}]}],
    inferenceConfig={"maxTokens": 2048, "temperature": 0.7}
)
```
Sends the prompt to the model. Breaking down the parameters:
- `modelId` — which AI model to use
- `messages` — the conversation (just one user message here)
- `maxTokens: 2048` — maximum length of the response (roughly 1,500 words)
- `temperature: 0.7` — controls randomness (0 = deterministic, 1 = very creative). 0.7 is a common default for varied but coherent output.

```python
cost = (input_tokens / 1000 * 0.0008) + (output_tokens / 1000 * 0.0032)
```
Calculates the cost. Bedrock charges per token:
- Input (what you send): $0.0008 per 1,000 tokens
- Output (what you get back): $0.0032 per 1,000 tokens
- A "token" is roughly 3/4 of a word

**What you get:** A markdown blob with a generic JD. Functional, but flat — no structured data, no skill categorization, no market backing for the salary guess.

---

### 3. `02_job_architecture_crew.py` — The 4-Agent Crew

This is the main file. It has three sections: agents, tasks, and the crew runner.

#### Section A: The LLM

```python
llm = LLM(model="bedrock/amazon.nova-pro-v1:0", temperature=0.7)
```

One LLM instance shared by all four agents. The `bedrock/` prefix tells crewAI (via litellm) to route requests to Amazon Bedrock. All four agents use the same model — what makes them different is their role, goal, and backstory.

#### Section B: The Four Agents

Each agent is defined with:
- **role** — a job title (shown in logs)
- **goal** — what the agent is trying to achieve
- **backstory** — a persona that shapes how the LLM writes (this gets injected into the system prompt)
- **llm** — which AI model to use
- **verbose=True** — print what the agent is doing (useful for debugging)

**Agent 1: Market Research Analyst**
```python
backstory="You spent a decade at Mercer and Radford running compensation surveys..."
```
This persona makes the LLM write like a compensation analyst — specific salary ranges, market demand assessments, industry context. Without the backstory, you'd get vaguer, more generic output.

**Agent 2: Skills Taxonomy Analyst**
```python
backstory="Former head of skills architecture at LinkedIn..."
```
Makes the LLM think in skill categories and importance levels instead of dumping a flat list.

**Agent 3: Competency Framework Designer**
```python
backstory="You designed competency models for Deloitte's human capital practice..."
```
Produces structured proficiency levels (junior → lead) with assessment methods — something a generic prompt wouldn't think to include.

**Agent 4: Job Description Composer**
```python
backstory="You write job descriptions for a living..."
```
Focuses on clarity, inclusive language, and separating must-haves from nice-to-haves.

#### Section C: The Tasks

Tasks define WHAT each agent does and HOW they connect.

```python
t1 = Task(
    description="Research the market landscape...",
    expected_output="Market research report...",
    agent=market_researcher,
    output_pydantic=MarketResearchOutput,
)
```

- `description` — the actual prompt/instruction for the agent
- `expected_output` — a brief hint about the format (crewAI uses this internally)
- `agent` — which agent handles this task
- `output_pydantic` — the schema the output must match

**The key concept — `context`:**

```python
t2 = Task(
    ...
    context=[t1],  # <-- This agent can see t1's output
)

t3 = Task(
    ...
    context=[t1, t2],  # <-- This agent can see both t1 and t2's output
)

t4 = Task(
    ...
    context=[t1, t2, t3],  # <-- This agent sees everything
)
```

This is how agents pass data. When t2 runs, crewAI automatically injects t1's JSON output into t2's prompt. By t4, the JD Composer has access to market research + skills + competencies — all as structured JSON.

#### Section D: The Crew Runner

```python
crew = Crew(
    agents=[market_researcher, skills_analyst, competency_designer, jd_composer],
    tasks=tasks,
    process=Process.sequential,
    verbose=True,
)
result = crew.kickoff()
```

- `Process.sequential` — agents run one after another (not in parallel). Agent 2 waits for Agent 1 to finish, etc.
- `crew.kickoff()` — starts the pipeline. Returns a result object with the final output and token usage.

```python
if result.pydantic:
    print(json.dumps(result.pydantic.model_dump(), indent=2))
```

If the output was successfully parsed into the Pydantic schema, print it as formatted JSON. `.model_dump()` converts the Pydantic object to a Python dict, `json.dumps(..., indent=2)` pretty-prints it.

---

## How the Data Flows

```
"Senior ML Engineer"
        │
        ▼
┌─────────────────────┐
│ Market Research      │ → salary: $120K-$220K, demand: High, remote: common
│ Analyst              │   alternative titles, industry context
└─────────┬───────────┘
          │ (JSON passed as context)
          ▼
┌─────────────────────┐
│ Skills Taxonomy      │ → 7 technical, 5 soft, 2 domain, 6 tools, 3 certs
│ Analyst              │   each tagged: required / preferred / nice-to-have
└─────────┬───────────┘
          │ (JSON from both agents passed as context)
          ▼
┌─────────────────────┐
│ Competency Framework │ → 6 competencies, each with Junior→Lead levels
│ Designer             │   assessment methods for each
└─────────┬───────────┘
          │ (JSON from all three agents passed as context)
          ▼
┌─────────────────────┐
│ Job Description      │ → Final structured JD with all data synthesized
│ Composer             │   ready to post or feed into an ATS
└─────────────────────┘
```

---

## How to Run It Yourself

### Step 1: Prerequisites

You need:
- An **AWS account** (free tier works, but Bedrock calls cost money — about $0.07 per run)
- **Python 3.12 or newer** installed
- **AWS credentials** set up (`aws configure` or environment variables `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`)
- **Nova Pro model enabled** in your Bedrock console (us-east-1 region)

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs: crewAI (the agent framework), boto3 (AWS SDK), python-dotenv (reads .env files), and pydantic.

### Step 3: Create Your .env File

```
AWS_DEFAULT_REGION=us-east-1
MODEL=bedrock/amazon.nova-pro-v1:0
```

This tells the scripts which AWS region and model to use.

### Step 4: Run the Baseline

```bash
python 01_baseline_single_prompt.py
```

This sends a single prompt to Nova Pro and prints the result. Takes about 6 seconds, costs ~$0.003.

### Step 5: Run the 4-Agent Crew

```bash
python 02_job_architecture_crew.py "Senior ML Engineer"
```

You can replace "Senior ML Engineer" with any job title:

```bash
python 02_job_architecture_crew.py "HR Business Partner"
python 02_job_architecture_crew.py "DevOps Team Lead"
python 02_job_architecture_crew.py "Product Designer"
```

Takes about 20 seconds, costs ~$0.07 per run. The output is structured JSON.

---

## Glossary

| Term | Meaning |
|------|---------|
| **Agent** | An AI "worker" with a specific role, goal, and personality (backstory). In crewAI, each agent gets its own system prompt. |
| **Task** | A specific job assigned to an agent. Includes instructions, expected output format, and optionally the output from previous tasks as context. |
| **Crew** | A group of agents working together on a set of tasks. Can run sequentially or in parallel. |
| **Pydantic** | A Python library for data validation. We use it to define JSON schemas that force the AI to output structured data. |
| **LLM** | Large Language Model — the AI "brain" (Nova Pro in our case). |
| **Token** | The unit LLMs use to measure text. Roughly 3/4 of a word. Both input and output are counted. |
| **Amazon Bedrock** | AWS service that lets you use AI models (Nova, Claude, Llama, etc.) via API without managing infrastructure. |
| **boto3** | The official AWS SDK for Python. Used to call Bedrock's API. |
| **litellm** | A routing library that translates between different LLM APIs. crewAI uses it internally so you can use Bedrock, OpenAI, etc. with the same code. |
| **Sequential process** | Agents run one after another. Agent 2 waits for Agent 1 to finish before starting. |
| **Context (in tasks)** | The output from previous tasks that gets injected into the current task's prompt. This is how agents share information. |
| **Schema** | A definition of what data should look like — field names, types, which fields are required. |
| **ATS** | Applicant Tracking System — software companies use to manage job postings and candidates (Greenhouse, Lever, Workday). |
| **HRIS** | Human Resource Information System — software for managing employee data (BambooHR, SAP SuccessFactors). |
