# WellAI — Multi-Agent Future Well-being Analyzer

WellAI is a complete multi-agent LLM project for evaluating how AI and automation may affect future human well-being. It combines specialized agents, RAG/evidence retrieval, a critic stage, deterministic scoring, scenario analysis, a FastAPI backend, and a Streamlit dashboard.

## What is implemented

- Orchestrator agent: converts a user scenario into analysis dimensions and tasks.
- Economic agent: employment, income, productivity, inequality.
- Social agent: stress, work-life balance, job satisfaction, social effects.
- Technology agent: task-level automation feasibility and capability limits.
- Ethics/Risk agent: privacy, bias, surveillance, fairness, over-dependence.
- Evidence/RAG layer: local vector search using ChromaDB + TF-IDF vectors.
- Critic agent: checks unsupported or overconfident claims.
- Deterministic scoring engine: calculates dimension scores from structured findings.
- Synthesis agent: creates the final balanced assessment and recommendations.
- Scenario simulation: occupation, sector, region, year, automation percentage, free-text scenario.
- Document ingestion: add your own PDF/TXT/MD evidence from the dashboard.
- Clear dashboard: overview, charts, agent findings, evidence, disagreements, critic notes, recommendations.
- Demo mode: works without an API key using deterministic, scenario-aware heuristics.
- LLM mode: set an OpenAI API key and `DEMO_MODE=false`.

## Architecture

```text
User / Streamlit Dashboard
          |
          v
      FastAPI API
          |
          v
     LangGraph Flow
          |
          v
   Orchestrator Agent
          |
          v
    Evidence / RAG
          |
          v
  Parallel Specialist Agents
  | Economic | Social |
  | Technology | Ethics |
          |
          v
      Critic Agent
          |
          v
 Deterministic Scoring
          |
          v
     Synthesis Agent
          |
          v
 Dashboard + Recommendations
```

## Quick start

Python 3.10+ is recommended.

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Copy `.env.example` to `.env`.

For instant offline-style demo mode:

```env
DEMO_MODE=true
```

For real LLM reasoning:

```env
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-5-mini
DEMO_MODE=false
```

If your account uses another available OpenAI model, change `OPENAI_MODEL`.

### 4. Start backend

From the project root:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

API docs:

```text
http://localhost:8000/docs
```

### 5. Start dashboard

Open a second terminal in the same project folder:

```bash
streamlit run frontend/app.py
```

The dashboard normally opens at:

```text
http://localhost:8501
```

## Suggested demo scenario

- Occupation: Software Engineer
- Sector: Technology
- Region: India
- Target year: 2035
- Automation level: 45%
- Scenario: "AI assistants automate repetitive coding, testing, documentation and support tasks while humans remain responsible for architecture, product decisions and high-risk changes."

Then click **Run multi-agent analysis**.

## Project structure

```text
wellai_project/
├── backend/
│   └── app/
│       ├── agents/
│       │   └── specialists.py
│       ├── rag/
│       │   └── store.py
│       ├── services/
│       │   ├── llm.py
│       │   └── scoring.py
│       ├── graph.py
│       ├── main.py
│       └── models.py
├── frontend/
│   └── app.py
├── data/
│   └── seed_sources.json
├── tests/
│   └── test_scoring.py
├── .env.example
├── requirements.txt
└── README.md
```

## Important academic note

The tool is a decision-support prototype, not a system that can predict the future with certainty. Scores should be interpreted as structured scenario assessments based on retrieved evidence and stated assumptions. For serious research use, replace the starter evidence summaries with your selected peer-reviewed papers, policy reports, and verified datasets.


---

# Student & Teacher Mental Health Module

The project now includes a second module focused on **mental health and well-being in education**.

It deliberately separates:

```text
General mental-health factors
        +
AI-related mental-health effects
        ↓
Role-specific evidence retrieval
        ↓
Evidence-only LLM synthesis
```

The dashboard includes a **Role** selector for `Student` or `Teacher`.

## Bundled data

### Student
`data/mental_health/students_mental_health_survey.csv`

The supplied student dataset contains 7,022 records with variables such as stress, depression, anxiety, sleep quality, physical activity, diet quality, social support, financial stress and credit load.

It does **not** contain an AI-exposure field. Therefore it is used for:
- general descriptive mental-health analysis
- a research/demo stress-pattern model

It is **not** used to claim that AI caused a mental-health outcome.

### Teacher
`data/mental_health/OSF_DIB II.xlsx`

The supplied teacher dataset contains 1,341 Indonesian teachers, including:
- Teacher Subjective Well-being (TSWB)
- Student-Teacher Relationship (STR)
- demographics and employment information

The project also bundles the supplied related paper under `data/mental_health/references/`.

## New API endpoints

### 1. Mental-health overview

```http
GET /mental-health/overview
```

Returns dataset sizes, descriptive summaries and held-out ML metrics.

### 2. Evidence-only mental-health Q&A

```http
POST /mental-health/ask
```

Example:

```json
{
  "role": "student",
  "scope": "both",
  "question": "How can AI affect student anxiety and well-being?",
  "top_k": 6
}
```

`scope` can be:
- `general`
- `ai`
- `both`

The endpoint:
1. filters evidence by role and scope
2. retrieves relevant sources
3. sends only those sources to the LLM
4. requires evidence tags such as `[E1]`
5. returns answer, key points, confidence, evidence gap and the exact evidence used

The LLM is explicitly instructed **not to fill evidence gaps using outside model knowledge**.

### 3. Research/demo ML prediction

```http
POST /mental-health/predict
```

Two models are bundled:

- Student: Logistic Regression predicting the dataset-defined elevated-stress pattern (`Stress_Level >= 4`)
- Teacher: Random Forest regression estimating `TSWB_Mean` on the supplied 1–4 scale

These models are **not clinical diagnostic models**.

Re-train them with:

```bash
python scripts/train_mental_health_models.py
```

## Mental-health architecture

```text
Question + Role
      |
      v
Role / scope router
      |
      v
Mental-health RAG
      |
      +--> Student evidence
      |     |-- general
      |     `-- AI-related
      |
      `--> Teacher evidence
            |-- general
            `-- AI-related
      |
      v
Evidence-only LLM synthesis
      |
      v
Answer + citations + confidence + evidence gaps

Optional parallel path:
Supplied dataset --> ML model --> research/demo estimate
```

## Evidence included

The mental-health evidence collection includes:
- WHO adolescent mental-health guidance
- peer-reviewed reviews on AI and student well-being
- UNESCO guidance on GenAI in education
- OECD TALIS 2024 teacher well-being/work-stress evidence
- recent TALIS-based research on AI teaching applications and teacher work stress
- the supplied teacher well-being dataset article
- summaries calculated from the supplied student and teacher datasets

The source metadata is stored in:

```text
data/mental_health/mental_health_sources.json
```

## Important limitation

WellAI is a research and educational decision-support prototype. It does not diagnose mental-health conditions, replace a clinician, or establish causal AI effects from observational data.
