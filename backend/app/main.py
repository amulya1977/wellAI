from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader

from backend.app.graph import WellbeingGraph
from backend.app.services.mental_health import MentalHealthService
from backend.app.models import (
    AnalysisResponse,
    ScenarioRequest,
    UploadResult,
    MentalHealthAskRequest,
    MentalHealthAskResponse,
    MentalHealthPredictRequest,
    MentalHealthPredictResponse,
    MentalHealthOverview,
)

app = FastAPI(
    title="WellAI Multi-Agent Well-being API",
    version="1.0.0",
    description="Evidence-backed multi-agent scenario analysis for AI, automation and future well-being.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = WellbeingGraph()
mental_health = MentalHealthService(engine.llm)


@app.get("/")
def root():
    return {
        "name": "WellAI",
        "status": "ready",
        "mode": engine.llm.mode,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": engine.llm.mode,
        "documents": len(engine.store.documents),
        "mental_health_evidence": len(mental_health.sources),
        "mental_health_models": ["student", "teacher"],
        "mental_health_datasets": len(mental_health.catalog),
    }


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(request: ScenarioRequest):
    try:
        return engine.analyze(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc




@app.get("/mental-health/overview", response_model=MentalHealthOverview)
def mental_health_overview():
    return mental_health.overview()


@app.get("/mental-health/datasets")
def mental_health_datasets(role: str | None = None):
    if role is not None and role not in {"student", "teacher"}:
        raise HTTPException(status_code=400, detail="role must be student or teacher")
    return {"datasets": mental_health.dataset_catalog(role)}


@app.post("/mental-health/datasets/sync")
def mental_health_datasets_sync():
    try:
        results = mental_health.sync_datasets()
        return {"results": results, "datasets": mental_health.dataset_catalog()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset sync failed: {exc}") from exc


@app.post("/mental-health/ask", response_model=MentalHealthAskResponse)
def mental_health_ask(request: MentalHealthAskRequest):
    try:
        return mental_health.ask(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Mental-health evidence analysis failed: {exc}") from exc


@app.post("/mental-health/predict", response_model=MentalHealthPredictResponse)
def mental_health_predict(request: MentalHealthPredictRequest):
    try:
        return mental_health.predict(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Mental-health model prediction failed: {exc}") from exc


@app.post("/documents/upload", response_model=UploadResult)
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "uploaded_document"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(status_code=400, detail="Supported formats: PDF, TXT, MD")

    raw = await file.read()
    try:
        if suffix == ".pdf":
            reader = PdfReader(BytesIO(raw))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        else:
            text = raw.decode("utf-8", errors="ignore")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse document: {exc}") from exc

    indexed = engine.store.add_document(filename, text)
    if indexed == 0:
        raise HTTPException(status_code=400, detail="No readable text found in document")
    return UploadResult(
        filename=filename,
        indexed_characters=indexed,
        message="Document added to the local evidence index.",
    )
