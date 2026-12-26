from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.app.models import (
    MentalHealthAskRequest,
    MentalHealthAskResponse,
    MentalHealthEvidenceItem,
    MentalHealthOverview,
    MentalHealthPredictRequest,
    MentalHealthPredictResponse,
)
from backend.app.services.llm import LLMService


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "mental_health"
SOURCES_FILE = DATA_DIR / "mental_health_sources.json"
SUMMARIES_FILE = DATA_DIR / "dataset_summaries.json"
METRICS_FILE = DATA_DIR / "model_metrics.json"
STUDENT_MODEL_FILE = DATA_DIR / "student_stress_model.joblib"
TEACHER_MODEL_FILE = DATA_DIR / "teacher_wellbeing_model.joblib"


class MentalHealthService:
    def __init__(self, llm: LLMService | None = None) -> None:
        self.llm = llm or LLMService()
        self.sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
        self.summaries = json.loads(SUMMARIES_FILE.read_text(encoding="utf-8"))
        self.metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        try:
            self.student_model = joblib.load(STUDENT_MODEL_FILE)
            self.teacher_model = joblib.load(TEACHER_MODEL_FILE)
        except Exception:
            # Rebuild artifacts with the locally installed scikit-learn version if
            # a bundled model is incompatible with the user's environment.
            from scripts.train_mental_health_models import train_student, train_teacher
            self.metrics = {"student": train_student(), "teacher": train_teacher()}
            METRICS_FILE.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
            self.student_model = joblib.load(STUDENT_MODEL_FILE)
            self.teacher_model = joblib.load(TEACHER_MODEL_FILE)

    def overview(self) -> MentalHealthOverview:
        return MentalHealthOverview(
            student={
                "dataset_rows": self.summaries["student"]["rows"],
                "dataset_columns": len(self.summaries["student"]["columns"]),
                "model": self.metrics["student"],
                "summary": self.summaries["student"],
            },
            teacher={
                "dataset_rows": self.summaries["teacher"]["rows"],
                "model": self.metrics["teacher"],
                "summary": self.summaries["teacher"],
            },
            evidence_documents=len(self.sources),
        )

    def _eligible(self, role: str, scope: str) -> List[dict]:
        out = []
        for item in self.sources:
            role_ok = item["role"] in {role, "both"}
            scope_ok = scope == "both" or item["scope"] in {scope, "both"}
            if role_ok and scope_ok:
                out.append(item)
        return out

    def retrieve(self, role: str, scope: str, question: str, top_k: int = 5) -> List[MentalHealthEvidenceItem]:
        docs = self._eligible(role, scope)
        if not docs:
            return []
        corpus = [d["text"] + " " + d["title"] for d in docs]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
        matrix = vectorizer.fit_transform(corpus)
        q = vectorizer.transform([question])
        q_norm = np.sqrt(q.multiply(q).sum())
        d_norm = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
        sims = np.asarray((matrix @ q.T).todense()).ravel()
        denom = np.maximum(d_norm * max(float(q_norm), 1e-12), 1e-12)
        sims = sims / denom
        order = np.argsort(-sims)[: min(top_k, len(docs))]

        return [
            MentalHealthEvidenceItem(
                id=docs[i]["id"],
                role=docs[i]["role"],
                scope=docs[i]["scope"],
                title=docs[i]["title"],
                organization=docs[i]["organization"],
                year=int(docs[i]["year"]),
                url=docs[i].get("url", ""),
                study_type=docs[i].get("study_type", ""),
                text=docs[i]["text"],
                relevance=round(float(max(0.0, min(1.0, sims[i]))), 3),
            )
            for i in order
        ]

    def _dataset_note(self, role: str) -> str:
        if role == "student":
            s = self.summaries["student"]
            return (
                f"The supplied student dataset has {s['rows']} records. It contains general mental-health, "
                "academic and lifestyle variables but no AI-use variable, so it cannot establish AI effects. "
                "Dataset observations are descriptive and the ML model is a research/demo estimate."
            )
        s = self.summaries["teacher"]
        return (
            f"The supplied teacher dataset has {s['rows']} Indonesian teachers. Teacher subjective well-being "
            f"and student-teacher relationship correlate at about r={s['correlation_tswb_str']:.2f}. "
            "The data are self-report/correlational and should not be generalized directly to Indian teachers."
        )

    def ask(self, request: MentalHealthAskRequest) -> MentalHealthAskResponse:
        evidence = self.retrieve(request.role, request.scope, request.question, request.top_k)
        dataset_note = self._dataset_note(request.role)
        if not evidence:
            return MentalHealthAskResponse(
                role=request.role,
                scope=request.scope,
                question=request.question,
                answer="Insufficient evidence in the current mental-health knowledge base.",
                key_points=[],
                evidence=[],
                evidence_gap="No relevant evidence was retrieved.",
                confidence="low",
                dataset_note=dataset_note,
                mode=self.llm.mode,
            )

        if self.llm.demo_mode:
            top = evidence[:3]
            cited = [f"[E{i}] {item.text}" for i, item in enumerate(top, start=1)]
            answer = (
                f"Based only on the retrieved {request.role} evidence, the current literature and supplied data "
                "suggest a mixed picture rather than a single universal effect. "
                + " ".join(cited)
            )
            key_points = [
                f"[E{i}] {item.text.split('.')[0].strip()}."
                for i, item in enumerate(top, start=1)
            ]
            gap = (
                "This answer is evidence-limited. The supplied datasets are observational/descriptive and do not "
                "contain controlled AI exposure, so causal claims about AI and mental health are not supported."
            )
            return MentalHealthAskResponse(
                role=request.role,
                scope=request.scope,
                question=request.question,
                answer=answer,
                key_points=key_points,
                evidence=evidence,
                evidence_gap=gap,
                confidence="moderate" if len(evidence) >= 3 else "low",
                dataset_note=dataset_note,
                mode=self.llm.mode,
            )

        blocks = []
        for idx, item in enumerate(evidence, start=1):
            blocks.append(
                f"[E{idx}] {item.title} | {item.organization} | {item.year} | "
                f"type={item.study_type} | scope={item.scope}\n{item.text}"
            )
        system_prompt = """You are an evidence-grounded educational mental-health research assistant.
Use ONLY the evidence blocks provided by the user. Do not use outside knowledge.
Do not diagnose a person, assign a disorder, or give treatment instructions.
Distinguish association from causation. If evidence is limited, conflicting, from another country,
or does not contain AI exposure, say so clearly. Every substantive factual claim in the answer
must include an evidence tag like [E1]. Return JSON with keys:
answer (string), key_points (array of strings), evidence_gap (string), confidence (low|moderate|high).
The answer should be concise but useful and directly address the question."""
        user_prompt = (
            f"Role: {request.role}\nScope: {request.scope}\nQuestion: {request.question}\n\n"
            f"Dataset note: {dataset_note}\n\nEvidence:\n" + "\n\n".join(blocks)
        )
        try:
            data = self.llm.json(system_prompt, user_prompt)
            confidence = str(data.get("confidence", "moderate")).lower()
            if confidence not in {"low", "moderate", "high"}:
                confidence = "moderate"
            return MentalHealthAskResponse(
                role=request.role,
                scope=request.scope,
                question=request.question,
                answer=str(data.get("answer", "")).strip() or "Insufficient evidence in the current knowledge base.",
                key_points=[str(x) for x in data.get("key_points", [])][:8],
                evidence=evidence,
                evidence_gap=str(data.get("evidence_gap", "")).strip() or "No additional evidence gap was stated.",
                confidence=confidence,
                dataset_note=dataset_note,
                mode=self.llm.mode,
            )
        except Exception as exc:
            # Fail safely to evidence-only extractive mode rather than fabricate an answer.
            answer = " ".join(x.text for x in evidence[:3])
            return MentalHealthAskResponse(
                role=request.role,
                scope=request.scope,
                question=request.question,
                answer=answer,
                key_points=[x.title for x in evidence[:3]],
                evidence=evidence,
                evidence_gap=f"LLM synthesis was unavailable ({type(exc).__name__}); showing retrieved evidence only.",
                confidence="low",
                dataset_note=dataset_note,
                mode=self.llm.mode,
            )

    def predict(self, request: MentalHealthPredictRequest) -> MentalHealthPredictResponse:
        f = request.features
        if request.role == "student":
            required = [
                "Age", "Course", "Gender", "CGPA", "Sleep_Quality", "Physical_Activity",
                "Diet_Quality", "Social_Support", "Relationship_Status", "Substance_Use",
                "Counseling_Service_Use", "Family_History", "Chronic_Illness",
                "Financial_Stress", "Extracurricular_Involvement", "Semester_Credit_Load",
                "Residence_Type",
            ]
            missing = [k for k in required if k not in f]
            if missing:
                raise ValueError("Missing student features: " + ", ".join(missing))
            frame = pd.DataFrame([{k: f[k] for k in required}])
            prob = float(self.student_model.predict_proba(frame)[0, 1])
            label = "elevated-stress pattern" if prob >= 0.5 else "non-elevated-stress pattern"
            prediction = {
                "label": label,
                "estimated_probability": round(prob, 3),
                "target_definition": "Stress_Level >= 4 in the supplied dataset",
                "interpretation": "A research/demo pattern estimate, not a clinical assessment.",
            }
        else:
            required = ["Age", "Teaching Level", "Sex", "Domicile", "Employment Status", "STR_Mean"]
            missing = [k for k in required if k not in f]
            if missing:
                raise ValueError("Missing teacher features: " + ", ".join(missing))
            frame = pd.DataFrame([{k: f[k] for k in required}])
            score = float(self.teacher_model.predict(frame)[0])
            score = max(1.0, min(4.0, score))
            prediction = {
                "predicted_TSWB_mean": round(score, 3),
                "scale": "1–4",
                "interpretation": "Research/demo estimate of teacher subjective well-being in the supplied Indonesian dataset.",
            }

        return MentalHealthPredictResponse(
            role=request.role,
            prediction=prediction,
            model_metrics=self.metrics[request.role],
        )
