from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ScenarioRequest(BaseModel):
    occupation: str = Field(..., min_length=2)
    sector: str = "General"
    region: str = "Global"
    target_year: int = Field(2035, ge=2026, le=2100)
    automation_level: int = Field(40, ge=0, le=100)
    scenario: str = Field(..., min_length=10)
    user_question: str = "Evaluate the implications for future well-being."


class AgentFinding(BaseModel):
    dimension: str
    direction: Literal["positive", "negative", "mixed", "uncertain"]
    impact: float = Field(..., ge=-1.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str
    evidence_ids: List[str] = []


class AgentOutput(BaseModel):
    agent: str
    summary: str
    findings: List[AgentFinding]
    assumptions: List[str] = []


class EvidenceItem(BaseModel):
    id: str
    title: str
    organization: str
    year: int
    url: str = ""
    text: str
    relevance: float = 0.0


class CriticOutput(BaseModel):
    supported_claims: List[str] = []
    concerns: List[str] = []
    conflicts: List[str] = []
    revision_guidance: List[str] = []


class ScoreCard(BaseModel):
    employment: float
    income: float
    productivity: float
    mental_wellbeing: float
    work_life_balance: float
    skill_development: float
    equality_fairness: float
    overall: float
    label: str


class AnalysisResponse(BaseModel):
    request: ScenarioRequest
    plan: Dict[str, List[str]]
    evidence: List[EvidenceItem]
    agents: Dict[str, AgentOutput]
    critic: CriticOutput
    scores: ScoreCard
    executive_summary: str
    key_benefits: List[str]
    key_risks: List[str]
    recommendations: List[str]
    uncertainty_note: str
    mode: str


class UploadResult(BaseModel):
    filename: str
    indexed_characters: int
    message: str


class MentalHealthAskRequest(BaseModel):
    role: Literal["student", "teacher"]
    question: str = Field(..., min_length=5)
    scope: Literal["both", "general", "ai"] = "both"
    top_k: int = Field(5, ge=2, le=8)


class MentalHealthEvidenceItem(BaseModel):
    id: str
    role: str
    scope: str
    title: str
    organization: str
    year: int
    url: str = ""
    study_type: str = ""
    text: str
    relevance: float = 0.0


class MentalHealthAskResponse(BaseModel):
    role: Literal["student", "teacher"]
    scope: Literal["both", "general", "ai"]
    question: str

    # Hybrid-answer design: the LLM first gives a clearly labelled baseline
    # explanation, then the evidence layer checks that explanation.
    llm_baseline_answer: str = ""
    answer: str
    key_points: List[str] = []

    retrieval_queries: List[str] = []
    evidence: List[MentalHealthEvidenceItem]
    evidence_supported: List[str] = []
    evidence_partially_supported: List[str] = []
    not_verified_by_evidence: List[str] = []

    evidence_gap: str
    confidence: Literal["low", "moderate", "high"]
    dataset_note: str
    mode: str
    safety_note: str = (
        "Educational/research summary only; not a clinical diagnosis or medical advice. "
        "LLM-only statements are separated from evidence-verified statements."
    )


class MentalHealthPredictRequest(BaseModel):
    role: Literal["student", "teacher"]
    features: Dict[str, object]


class MentalHealthPredictResponse(BaseModel):
    role: Literal["student", "teacher"]
    prediction: Dict[str, object]
    model_metrics: Dict[str, object]
    safety_note: str = "Research/demo estimate only; not a clinical diagnosis."


class MentalHealthOverview(BaseModel):
    student: Dict[str, object]
    teacher: Dict[str, object]
    evidence_documents: int
    datasets: List[Dict[str, object]] = []
