from __future__ import annotations

import json
from typing import Dict, List, TypedDict

try:
    from langgraph.graph import END, START, StateGraph
except ImportError:
    END = START = StateGraph = None

from backend.app.agents.specialists import MultiAgentTeam
from backend.app.models import (
    AgentOutput,
    AnalysisResponse,
    CriticOutput,
    EvidenceItem,
    ScenarioRequest,
    ScoreCard,
)
from backend.app.rag.store import EvidenceStore
from backend.app.services.llm import LLMService
from backend.app.services.scoring import compute_scores


class GraphState(TypedDict, total=False):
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


class WellbeingGraph:
    def __init__(self) -> None:
        self.llm = LLMService()
        self.store = EvidenceStore()
        self.team = MultiAgentTeam(self.llm)
        self.graph = self._build_graph() if StateGraph is not None else None

    def _build_graph(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("orchestrator", self._orchestrator)
        workflow.add_node("evidence", self._evidence)
        workflow.add_node("specialists", self._specialists)
        workflow.add_node("critic", self._critic)
        workflow.add_node("scoring", self._scoring)
        workflow.add_node("synthesis", self._synthesis)

        workflow.add_edge(START, "orchestrator")
        workflow.add_edge("orchestrator", "evidence")
        workflow.add_edge("evidence", "specialists")
        workflow.add_edge("specialists", "critic")
        workflow.add_edge("critic", "scoring")
        workflow.add_edge("scoring", "synthesis")
        workflow.add_edge("synthesis", END)
        return workflow.compile()

    def _orchestrator(self, state: GraphState) -> GraphState:
        return {"plan": self.team.orchestrate(state["request"])}

    def _evidence(self, state: GraphState) -> GraphState:
        r = state["request"]
        query = (
            f"AI automation future of work well-being {r.occupation} {r.sector} {r.region} "
            f"employment productivity income stress skills ethics privacy fairness {r.scenario}"
        )
        return {"evidence": self.store.query(query, k=6)}

    def _specialists(self, state: GraphState) -> GraphState:
        return {
            "agents": self.team.run_specialists(
                state["request"], state["plan"], state["evidence"]
            )
        }

    def _critic(self, state: GraphState) -> GraphState:
        return {"critic": self.team.critique(state["agents"], state["evidence"])}

    def _scoring(self, state: GraphState) -> GraphState:
        return {"scores": compute_scores(state["agents"])}

    def _synthesis(self, state: GraphState) -> GraphState:
        req = state["request"]
        scores = state["scores"]
        agents = state["agents"]
        critic = state["critic"]

        if self.llm.demo_mode:
            benefits = self._top_findings(agents, positive=True)
            risks = self._top_findings(agents, positive=False)
            recs = [
                "Automate tasks gradually and keep human review for high-impact decisions.",
                "Pair deployment with role-specific reskilling instead of treating task automation as immediate headcount reduction.",
                "Track worker stress, workload, autonomy and job quality alongside productivity metrics.",
                "Use clear privacy, fairness and accountability rules for AI-assisted monitoring or evaluation.",
                "Re-run the assessment with alternative automation levels to expose scenario sensitivity.",
            ]
            summary = (
                f"For {req.occupation} in {req.region}, the {req.automation_level}% automation scenario produces an "
                f"overall well-being score of {scores.overall}/10 ({scores.label.lower()}). "
                f"The strongest upside is typically productivity and skill augmentation, while employment security, "
                f"fairness and worker stress remain the main transition risks. The result is conditional on deployment "
                f"quality, access to reskilling and meaningful human oversight."
            )
            return {
                "executive_summary": summary,
                "key_benefits": benefits,
                "key_risks": risks,
                "recommendations": recs,
                "uncertainty_note": "This is a scenario-based decision-support assessment, not a prediction. Long-run outcomes depend on adoption speed, regulation, organizational choices, labour-market adjustment and future model capabilities.",
            }

        payload = {
            "request": req.model_dump(),
            "scores": scores.model_dump(),
            "agents": {k: v.model_dump() for k, v in agents.items()},
            "critic": critic.model_dump(),
        }
        data = self.llm.json(
            "You are the synthesis agent. Produce a balanced, evidence-aware final assessment. Preserve uncertainty and do not invent numeric facts.",
            f"Input:\n{json.dumps(payload)}\nReturn JSON with executive_summary (string), key_benefits (3-5 strings), key_risks (3-5 strings), recommendations (4-6 strings), uncertainty_note (string).",
        )
        return data

    @staticmethod
    def _top_findings(agents: Dict[str, AgentOutput], positive: bool) -> List[str]:
        candidates = []
        for output in agents.values():
            for f in output.findings:
                if (positive and f.impact > 0.12) or ((not positive) and f.impact < -0.12):
                    candidates.append((abs(f.impact) * f.confidence, f"{f.dimension.title()}: {f.rationale}"))
        candidates.sort(reverse=True, key=lambda x: x[0])
        return [text for _, text in candidates[:4]]

    def analyze(self, request: ScenarioRequest) -> AnalysisResponse:
        if self.graph is not None:
            state = self.graph.invoke({"request": request})
        else:
            state: GraphState = {"request": request}
            state.update(self._orchestrator(state))
            state.update(self._evidence(state))
            state.update(self._specialists(state))
            state.update(self._critic(state))
            state.update(self._scoring(state))
            state.update(self._synthesis(state))
        return AnalysisResponse(
            request=request,
            plan=state["plan"],
            evidence=state["evidence"],
            agents=state["agents"],
            critic=state["critic"],
            scores=state["scores"],
            executive_summary=state["executive_summary"],
            key_benefits=state["key_benefits"],
            key_risks=state["key_risks"],
            recommendations=state["recommendations"],
            uncertainty_note=state["uncertainty_note"],
            mode=self.llm.mode,
        )
