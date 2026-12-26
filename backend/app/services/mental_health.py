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
CATALOG_FILE = DATA_DIR / "dataset_catalog.json"
SUMMARIES_FILE = DATA_DIR / "dataset_summaries.json"
METRICS_FILE = DATA_DIR / "model_metrics.json"
STUDENT_MODEL_FILE = DATA_DIR / "student_stress_model.joblib"
TEACHER_MODEL_FILE = DATA_DIR / "teacher_wellbeing_model.joblib"


class MentalHealthService:
    def __init__(self, llm: LLMService | None = None) -> None:
        self.llm = llm or LLMService()
        self.sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
        self.catalog = json.loads(CATALOG_FILE.read_text(encoding="utf-8")) if CATALOG_FILE.exists() else []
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

    def _inspect_dataset(self, item: dict) -> dict:
        """Return lightweight local status for one registered research dataset."""
        out = dict(item)
        rel = item.get("local_path", "")
        path = ROOT / rel if rel else None
        out["downloaded"] = bool(path and path.exists())
        out["rows"] = item.get("expected_rows")
        out["columns_count"] = None
        out["sheets"] = []
        out["size_bytes"] = path.stat().st_size if path and path.exists() else None

        if not path or not path.exists():
            return out
        try:
            fmt = item.get("format")
            if fmt == "csv":
                df = pd.read_csv(path)
                out["rows"] = int(len(df))
                out["columns_count"] = int(len(df.columns))
                out["sample_columns"] = [str(c) for c in df.columns[:12]]
            elif fmt == "xlsx":
                xls = pd.ExcelFile(path)
                out["sheets"] = list(xls.sheet_names)
                # AIOAS stores two participant groups in separate sheets; the teacher
                # readiness and supplied teacher datasets have a main data sheet.
                total_rows = 0
                max_cols = 0
                for sheet in xls.sheet_names[:6]:
                    try:
                        frame = pd.read_excel(path, sheet_name=sheet)
                    except Exception:
                        continue
                    if len(frame) > 0:
                        total_rows += int(len(frame))
                        max_cols = max(max_cols, int(len(frame.columns)))
                if item.get("id") == "student_aioas_2026":
                    out["rows"] = total_rows or out["rows"]
                elif total_rows:
                    # For multi-sheet workbooks, expected_rows is usually the study N.
                    out["rows"] = out["rows"] or total_rows
                out["columns_count"] = max_cols or None
            elif fmt == "sav":
                try:
                    import pyreadstat
                    _, meta = pyreadstat.read_sav(str(path), metadataonly=True)
                    out["rows"] = int(meta.number_rows) if meta.number_rows is not None else out["rows"]
                    out["columns_count"] = int(meta.number_columns) if meta.number_columns is not None else None
                    out["sample_columns"] = list(meta.column_names[:12])
                except Exception:
                    pass
        except Exception as exc:
            out["inspection_error"] = str(exc)
        return out

    def dataset_catalog(self, role: str | None = None) -> List[dict]:
        items = [self._inspect_dataset(x) for x in self.catalog]
        if role in {"student", "teacher"}:
            items = [x for x in items if x.get("role") == role]
        return items

    def sync_datasets(self) -> List[dict]:
        """Download the small open research datasets registered in the catalog.

        TALIS is intentionally external-only because its public-use files are large; the
        dashboard still shows it as an official dataset source and links to OECD.
        """
        from scripts.download_research_datasets import sync_datasets
        results = sync_datasets()
        return results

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
            datasets=self.dataset_catalog(),
        )

    def _eligible(self, role: str, scope: str) -> List[dict]:
        """Return evidence documents allowed for the selected role and scope."""
        out = []
        for item in self.sources:
            role_ok = item["role"] in {role, "both"}
            scope_ok = scope == "both" or item["scope"] in {scope, "both"}
            if role_ok and scope_ok:
                out.append(item)
        return out

    def _local_query_expansion(self, role: str, scope: str, question: str) -> List[str]:
        """Deterministic query expansion used in demo mode and as an LLM fallback.

        The original implementation searched only the literal user question. A normal
        question such as "Is AI bad for teachers?" can use different wording from a
        paper (work stress, technostress, AI anxiety, workload). These role-aware
        expansions make retrieval much more forgiving without removing role filters.
        """
        queries = [question.strip()]

        if role == "student":
            if scope in {"general", "both"}:
                queries.extend([
                    "student mental health stress anxiety depression wellbeing academic workload sleep social support financial stress",
                    "university student wellbeing academic pressure lifestyle sleep physical activity social support",
                ])
            if scope in {"ai", "both"}:
                queries.extend([
                    "students artificial intelligence generative AI mental health wellbeing anxiety technostress dependence learning",
                    "university students AI career anxiety job security competition occupational uncertainty adaptation anxiety",
                    "AI in education student wellbeing personalized learning overreliance privacy social isolation digital fatigue",
                ])
        else:
            if scope in {"general", "both"}:
                queries.extend([
                    "teacher wellbeing work stress workload burnout job satisfaction student teacher relationship administrative workload",
                    "teacher occupational wellbeing teaching efficacy school connectedness working conditions workload marking stress",
                ])
            if scope in {"ai", "both"}:
                queries.extend([
                    "teachers artificial intelligence AI work stress workload wellbeing teaching applications lesson planning grading",
                    "teacher AI anxiety AI literacy self efficacy work engagement technology adoption",
                    "AI in education teacher readiness autonomy accountability privacy administrative workload professional development",
                ])

        # De-duplicate while preserving order.
        return list(dict.fromkeys(q for q in queries if q.strip()))[:8]

    def _baseline_and_queries(self, request: MentalHealthAskRequest) -> tuple[str, List[str]]:
        """Get an LLM baseline answer *before* evidence retrieval.

        This deliberately answers the user's usability concern: the endpoint should not
        fail just because the local evidence collection is incomplete. The baseline is
        always labelled as LLM-generated and is subsequently checked against evidence.
        """
        fallback_queries = self._local_query_expansion(
            request.role, request.scope, request.question
        )

        if self.llm.demo_mode:
            role_word = "students" if request.role == "student" else "teachers"
            baseline = (
                f"A reasonable starting explanation is that {role_word}' mental health and well-being are shaped "
                "by several interacting personal, academic/workplace, social and technology-related factors. "
                "AI can be helpful when it reduces repetitive work or improves access to support, but it can also "
                "create pressure through over-reliance, rapid change, uncertainty, privacy concerns or anxiety. "
                "The direction and size of these effects depend on how AI is used and on the surrounding context. "
                "This is an LLM baseline explanation and must be checked against the evidence shown below."
            )
            return baseline, fallback_queries

        system_prompt = """You are producing a PROVISIONAL educational explanation about student or teacher mental health.
This is the first stage of a hybrid LLM + evidence-validation system.
You may use your general model knowledge at this stage, but:
- do not diagnose a person or prescribe treatment;
- do not present causal claims with certainty;
- keep the answer concise and balanced;
- make clear that the explanation will be checked against research evidence next.
Also create 4-6 short evidence-retrieval queries using research vocabulary and synonyms, not just the exact wording of the question.
Return JSON with keys: baseline_answer (string), retrieval_queries (array of strings)."""
        user_prompt = (
            f"Role: {request.role}\nEvidence scope requested: {request.scope}\n"
            f"Question: {request.question}"
        )
        try:
            data = self.llm.json(system_prompt, user_prompt)
            baseline = str(data.get("baseline_answer", "")).strip()
            generated = [str(x).strip() for x in data.get("retrieval_queries", []) if str(x).strip()]
            queries = [request.question] + generated + fallback_queries[1:]
            queries = list(dict.fromkeys(queries))[:8]
            if not baseline:
                raise ValueError("Empty baseline answer")
            return baseline, queries
        except Exception:
            # Query answering should remain usable even when the first LLM call fails.
            role_word = "students" if request.role == "student" else "teachers"
            baseline = (
                f"Mental health and well-being for {role_word} can reflect multiple interacting general and "
                "technology-related factors. AI may reduce some forms of workload or improve access to assistance, "
                "while also introducing uncertainty, dependence, privacy or adaptation pressures. The evidence "
                "comparison below should be used to determine which parts are actually supported in this knowledge base."
            )
            return baseline, fallback_queries

    def retrieve_queries(
        self,
        role: str,
        scope: str,
        queries: List[str],
        top_k: int = 5,
    ) -> List[MentalHealthEvidenceItem]:
        """Retrieve evidence using the best match across several expanded queries."""
        docs = self._eligible(role, scope)
        if not docs:
            return []

        corpus = [
            " ".join([
                d.get("title", ""),
                d.get("organization", ""),
                d.get("study_type", ""),
                d.get("scope", ""),
                d.get("text", ""),
            ])
            for d in docs
        ]
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(corpus)
        d_norm = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1

        best_scores = np.zeros(len(docs), dtype=float)
        match_counts = np.zeros(len(docs), dtype=float)
        for query in queries:
            q = vectorizer.transform([query])
            q_norm = float(np.sqrt(q.multiply(q).sum()))
            if q_norm <= 1e-12:
                continue
            sims = np.asarray((matrix @ q.T).todense()).ravel()
            denom = np.maximum(d_norm * q_norm, 1e-12)
            sims = sims / denom
            best_scores = np.maximum(best_scores, sims)
            match_counts += (sims >= 0.04).astype(float)

        # Small coverage boost: evidence that matches several query variants is usually
        # more useful than a document matching only one accidental phrase.
        if queries:
            scores = best_scores + 0.035 * (match_counts / len(queries))
        else:
            scores = best_scores
        scores = np.clip(scores, 0.0, 1.0)
        order = np.argsort(-scores)[: min(top_k, len(docs))]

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
                relevance=round(float(scores[i]), 3),
            )
            for i in order
        ]

    def retrieve(self, role: str, scope: str, question: str, top_k: int = 5) -> List[MentalHealthEvidenceItem]:
        """Backward-compatible single-call retrieval used by tests/other code."""
        queries = self._local_query_expansion(role, scope, question)
        return self.retrieve_queries(role, scope, queries, top_k)

    def _dataset_note(self, role: str) -> str:
        if role == "student":
            s = self.summaries["student"]
            return (
                f"Dataset evidence includes the supplied {s['rows']}-record student survey for general stress/lifestyle factors, "
                "the USSQ validation dataset for academic stress/DASS-21/well-being, and the 860-student AIOAS dataset for "
                "AI-related occupational anxiety. The supplied stress dataset has no direct AI-use variable, and none of these "
                "observational/scale-validation datasets by themselves establish that AI causes a mental-health outcome."
            )
        s = self.summaries["teacher"]
        return (
            f"Dataset evidence includes the supplied {s['rows']}-teacher Indonesian well-being dataset (TSWB and STR), "
            "a teacher AI-literacy/AI-anxiety dataset, an India-specific 208-educator AI-TPACK/readiness dataset, and OECD TALIS 2024 "
            "as large-scale international context. Teacher subjective well-being and student-teacher relationship correlate at about "
            f"r={s['correlation_tswb_str']:.2f} in the supplied Indonesian dataset. These sources are observational/self-report and "
            "should not be interpreted as clinical diagnoses or universal causal effects."
        )

    def _demo_compare(
        self,
        request: MentalHealthAskRequest,
        baseline: str,
        evidence: List[MentalHealthEvidenceItem],
        queries: List[str],
        dataset_note: str,
    ) -> MentalHealthAskResponse:
        if evidence:
            top = evidence[: min(3, len(evidence))]
            supported = [
                f"[E{i}] {item.text.split('.')[0].strip()}."
                for i, item in enumerate(top, start=1)
            ]
            answer = (
                baseline
                + "\n\nEvidence check: the retrieved sources support a mixed, context-dependent interpretation. "
                + " ".join(supported)
            )
            partial = [
                "The direction of an AI effect can vary with implementation, population and context; the current evidence does not justify a universal causal claim."
            ]
            unverified = [
                "Any detail in the LLM baseline that is not explicitly reflected in E1-E3 remains unverified by the current local evidence collection."
            ]
            gap = (
                "The local evidence collection is not exhaustive. Dataset observations are mostly descriptive or observational, "
                "so evidence matching a claim does not automatically establish causation."
            )
            confidence = "moderate" if len(evidence) >= 3 else "low"
        else:
            supported = []
            partial = []
            unverified = ["No local evidence document was available to verify the LLM baseline answer."]
            answer = baseline
            gap = "No role/scope-matched evidence is currently loaded; the answer above is LLM-only and unverified."
            confidence = "low"

        return MentalHealthAskResponse(
            role=request.role,
            scope=request.scope,
            question=request.question,
            llm_baseline_answer=baseline,
            answer=answer,
            key_points=supported[:5],
            retrieval_queries=queries,
            evidence=evidence,
            evidence_supported=supported,
            evidence_partially_supported=partial,
            not_verified_by_evidence=unverified,
            evidence_gap=gap,
            confidence=confidence,
            dataset_note=dataset_note,
            mode=self.llm.mode,
        )

    def ask(self, request: MentalHealthAskRequest) -> MentalHealthAskResponse:
        # Stage 1: obtain a useful LLM explanation even before local RAG succeeds.
        baseline, queries = self._baseline_and_queries(request)

        # Stage 2: use role/scope-aware multi-query retrieval to find supporting or
        # conflicting evidence. The original user question remains one of the queries.
        evidence = self.retrieve_queries(
            request.role, request.scope, queries, request.top_k
        )
        dataset_note = self._dataset_note(request.role)

        if self.llm.demo_mode:
            return self._demo_compare(request, baseline, evidence, queries, dataset_note)

        if not evidence:
            return MentalHealthAskResponse(
                role=request.role,
                scope=request.scope,
                question=request.question,
                llm_baseline_answer=baseline,
                answer=baseline,
                key_points=[],
                retrieval_queries=queries,
                evidence=[],
                evidence_supported=[],
                evidence_partially_supported=[],
                not_verified_by_evidence=[
                    "The current local knowledge base did not contain role/scope-matched evidence to verify the LLM explanation."
                ],
                evidence_gap=(
                    "No local evidence was retrieved. Treat the displayed answer as a provisional LLM explanation, "
                    "not as evidence-backed fact. Add relevant studies/datasets or broaden the evidence scope."
                ),
                confidence="low",
                dataset_note=dataset_note,
                mode=self.llm.mode,
            )

        blocks = []
        for idx, item in enumerate(evidence, start=1):
            blocks.append(
                f"[E{idx}] {item.title} | {item.organization} | {item.year} | "
                f"type={item.study_type} | scope={item.scope} | retrieval_relevance={item.relevance}\n{item.text}"
            )

        system_prompt = """You are the EVIDENCE CHECKER in a hybrid educational mental-health Q&A system.
The user has already received a provisional LLM explanation. Your job is NOT to pretend that the local evidence proves every sentence.
Compare the provisional explanation with the supplied evidence blocks.

Rules:
- Do not diagnose a person or give treatment instructions.
- Distinguish association from causation.
- Evidence may support, partially support, contradict, or fail to cover an LLM claim.
- Country/population differences and observational designs are limitations, not proof of no effect.
- Cite evidence tags [E1], [E2], etc. for evidence-backed factual claims.
- You may keep useful general LLM context in the final answer, but explicitly label material that is not verified by the supplied evidence.
- Never invent a source or claim that a source measured something it did not measure.

Return JSON with exactly these keys:
answer: string (direct answer that combines useful explanation with transparent evidence qualification)
key_points: array of strings
evidence_supported: array of strings (each should include evidence tags)
evidence_partially_supported: array of strings (each should include evidence tags where possible)
not_verified_by_evidence: array of strings
evidence_gap: string
confidence: low|moderate|high
"""
        user_prompt = (
            f"Role: {request.role}\nScope: {request.scope}\nQuestion: {request.question}\n\n"
            f"PROVISIONAL LLM EXPLANATION:\n{baseline}\n\n"
            f"DATASET NOTE:\n{dataset_note}\n\n"
            "RETRIEVED EVIDENCE:\n" + "\n\n".join(blocks)
        )

        try:
            data = self.llm.json(system_prompt, user_prompt)
            confidence = str(data.get("confidence", "moderate")).lower()
            if confidence not in {"low", "moderate", "high"}:
                confidence = "moderate"

            supported = [str(x) for x in data.get("evidence_supported", [])][:8]
            partial = [str(x) for x in data.get("evidence_partially_supported", [])][:8]
            unverified = [str(x) for x in data.get("not_verified_by_evidence", [])][:8]
            key_points = [str(x) for x in data.get("key_points", [])][:8]

            return MentalHealthAskResponse(
                role=request.role,
                scope=request.scope,
                question=request.question,
                llm_baseline_answer=baseline,
                answer=str(data.get("answer", "")).strip() or baseline,
                key_points=key_points,
                retrieval_queries=queries,
                evidence=evidence,
                evidence_supported=supported,
                evidence_partially_supported=partial,
                not_verified_by_evidence=unverified,
                evidence_gap=str(data.get("evidence_gap", "")).strip()
                or "The local evidence collection is incomplete; unmatched LLM context remains provisional.",
                confidence=confidence,
                dataset_note=dataset_note,
                mode=self.llm.mode,
            )
        except Exception as exc:
            # Preserve usability: show the LLM baseline plus retrieved evidence rather
            # than replacing the whole answer with "no evidence".
            top = evidence[:3]
            supported = [
                f"[E{i}] Retrieved evidence: {item.text.split('.')[0].strip()}."
                for i, item in enumerate(top, start=1)
            ]
            return MentalHealthAskResponse(
                role=request.role,
                scope=request.scope,
                question=request.question,
                llm_baseline_answer=baseline,
                answer=baseline,
                key_points=supported,
                retrieval_queries=queries,
                evidence=evidence,
                evidence_supported=supported,
                evidence_partially_supported=[],
                not_verified_by_evidence=[
                    "Automated claim-by-claim comparison was unavailable; the baseline answer has not been fully verified."
                ],
                evidence_gap=f"Evidence-comparison LLM call was unavailable ({type(exc).__name__}).",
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
