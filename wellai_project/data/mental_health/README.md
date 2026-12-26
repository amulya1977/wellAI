# Mental-health module data

This folder is bundled with the project so the mental-health endpoints run locally.

## Supplied datasets

### Student dataset
- File: `students_mental_health_survey.csv`
- Rows: 7,022
- Variables: stress, depression, anxiety, sleep, physical activity, diet, social support, financial stress, credit load and other contextual fields.
- Important limitation: it has **no AI-use/exposure field**. It supports general/descriptive analysis and a research/demo stress classifier, not causal claims about AI.

### Teacher dataset
- File: `OSF_DIB II.xlsx`
- Rows: 1,341
- Measures: Teacher Subjective Well-being (TSWB), Student-Teacher Relationship (STR), and demographics.
- Article copy: `references/teacher_wellbeing_dataset_article.pdf`
- Important limitation: the sample is from Indonesia and is correlational/self-report.

## Models

Run:

```bash
python scripts/train_mental_health_models.py
```

Outputs:
- `student_stress_model.joblib`
- `teacher_wellbeing_model.joblib`
- `model_metrics.json`

These are **research/demo models, not diagnostic models**.

## Evidence RAG

`mental_health_sources.json` contains source metadata and evidence summaries tagged by:
- role: student / teacher / both
- scope: general / ai

`POST /mental-health/ask` filters by role/scope, retrieves the most relevant evidence, and asks the LLM to synthesize **only from that evidence**. If evidence is insufficient, the endpoint says so rather than filling the gap from model memory.
