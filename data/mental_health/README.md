# Mental-health data used by WellAI

WellAI deliberately separates **dataset evidence** from the LLM explanation.

## Bundled datasets

1. `students_mental_health_survey.csv` — 7,022 student records. Used for general student stress/lifestyle analysis and the research/demo student stress model. It does not contain direct AI-use variables.
2. `OSF_DIB II.xlsx` — 1,341 teachers from the supplied Indonesian teacher well-being dataset. Used for teacher subjective well-being (TSWB), student–teacher relationship (STR) and the research/demo teacher model.

## Best public research datasets registered by the project

Run:

```bash
python scripts/download_research_datasets.py
```

or click **Download best public research datasets** in the Streamlit mental-health dashboard.

The downloader retrieves the small open research files from their official Zenodo records:

- University Student Stressors Questionnaire (USSQ) — general academic stress, DASS-21 and Ryff psychological well-being.
- AI-Induced Occupational Anxiety Scale (AIOAS) — 860 university students; direct AI-related occupational-anxiety evidence.
- Psychological Dynamics between Teachers' AI Literacy and AI Anxiety — direct teacher AI-anxiety/literacy evidence.
- India Teacher Readiness / AI-TPACK — 208 educators; India-specific AI-readiness and training context.

OECD TALIS 2024 is also registered in the dataset catalog and shown in the dashboard as a large official external dataset. It is not automatically downloaded by this small project patch because the public-use files are large.

## Methodological rule

These datasets measure different constructs, populations and countries. WellAI does **not** merge them into a single artificial training table. The supplied student/teacher datasets power the existing research/demo ML models; the additional datasets are used as role- and topic-specific evidence for the hybrid Q&A endpoint.

All mental-health outputs are educational/research summaries, not clinical diagnoses.
