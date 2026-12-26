# WellAI Project Explanation

## One-line idea
WellAI is a multi-agent decision-support system that evaluates how an AI/automation scenario could affect future well-being across jobs, income, productivity, mental well-being, work-life balance, skills, and fairness.

## End-to-end flow

```text
Scenario from dashboard
        |
        v
Orchestrator creates tasks
        |
        v
RAG retrieves relevant evidence
        |
        v
4 specialist agents run in parallel
(Economic / Social / Technology / Ethics)
        |
        v
Critic checks uncertainty and conflicts
        |
        v
Deterministic scoring engine
        |
        v
Synthesis agent
        |
        v
Dashboard: scores + evidence + reasoning + recommendations
```

## Important design choice
The LLM does not directly invent the final numeric score. Each agent returns structured impact values and confidence values. Normal deterministic Python code maps those findings into seven dimension scores and a weighted overall score. This makes the result easier to explain and audit.

## Demo mode vs LLM mode
- Demo mode: no API key needed. Scenario-aware heuristics create structured agent findings so the complete product can be demonstrated immediately.
- LLM mode: the orchestrator, specialist agents, critic, and synthesis stage use the configured OpenAI model. Evidence retrieval and numeric scoring remain deterministic.

## RAG
Starter evidence summaries are stored in `data/seed_sources.json`. The evidence service creates TF-IDF vectors and stores/queries them in ChromaDB when Chroma is available. A local cosine-similarity fallback is included for resilience. Users can add PDF, TXT, or Markdown files from the dashboard.

## Why it is truly multi-agent
The agents have separate prompts, responsibilities, findings, assumptions, and outputs. The four specialist agents are executed concurrently. LangGraph controls the high-level workflow when installed.

## Best presentation demo
Use an occupation such as Software Engineer or Accountant, run 30%, 50%, and 75% automation scenarios, and compare how productivity improves while job-security, stress, fairness, and transition risks change.
