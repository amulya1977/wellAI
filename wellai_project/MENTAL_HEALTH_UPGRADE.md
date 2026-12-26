# Mental Health Upgrade

Added to the original WellAI project:

1. Student/Teacher role selector in the Streamlit dashboard.
2. Role-filtered mental-health evidence RAG.
3. General-vs-AI evidence scope selector.
4. `GET /mental-health/overview`.
5. `POST /mental-health/ask` for evidence-only LLM Q&A.
6. `POST /mental-health/predict` for research/demo ML estimates.
7. Bundled student survey dataset and teacher OSF dataset.
8. Bundled trained student Logistic Regression and teacher Random Forest models.
9. Reproducible training script under `scripts/train_mental_health_models.py`.
10. Evidence summaries from WHO, UNESCO, OECD TALIS, peer-reviewed AI/student well-being reviews,
    a TALIS-based teacher AI/stress study, and the supplied teacher dataset article.

Safety / academic note:
- ML predictions are not clinical diagnoses.
- The student dataset has no AI-exposure field, so it does not support causal claims about AI.
- The teacher dataset is correlational and based on Indonesian teachers.
- The evidence Q&A LLM is instructed to use only retrieved evidence and report gaps.
