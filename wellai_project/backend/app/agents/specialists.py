from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from backend.app.models import AgentFinding, AgentOutput, CriticOutput, EvidenceItem, ScenarioRequest
from backend.app.services.llm import LLMService


AGENT_CONFIG = {
    "economic": {
        "dimensions": ["employment", "income", "productivity", "inequality"],
        "focus": "jobs, wages, productivity, labour demand, inequality and transition costs",
    },
    "social": {
        "dimensions": ["mental wellbeing", "work-life balance", "job security", "skill development"],
        "focus": "stress, job satisfaction, autonomy, work-life balance, learning and social consequences",
    },
    "technology": {
        "dimensions": ["productivity", "skills", "employment"],
        "focus": "which tasks are realistically automatable, augmentation, capability limits and human oversight",
    },
    "ethics": {
        "dimensions": ["fairness", "privacy", "mental wellbeing", "equality"],
        "focus": "bias, privacy, surveillance, accountability, fairness, access and over-dependence",
    },
}


class MultiAgentTeam:
    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    def orchestrate(self, req: ScenarioRequest) -> Dict[str, List[str]]:
        if self.llm.demo_mode:
            return {
                "economic": ["Estimate job/task displacement", "Assess productivity and income effects", "Check distributional effects"],
                "social": ["Assess stress and job security", "Assess work-life balance", "Assess learning and adaptation"],
                "technology": ["Separate tasks from whole occupations", "Estimate automation feasibility", "Identify human-in-the-loop needs"],
                "ethics": ["Check privacy and surveillance", "Check bias/fairness", "Check accountability and unequal access"],
            }

        prompt = f"""Scenario:
Occupation: {req.occupation}
Sector: {req.sector}
Region: {req.region}
Target year: {req.target_year}
Automation level: {req.automation_level}%
Scenario: {req.scenario}
Question: {req.user_question}

Return JSON where keys are economic, social, technology, ethics and each value is a list of 2-4 concrete analysis tasks. Do not answer the question yet."""
        return self.llm.json("You are an orchestrator for a multi-agent well-being analysis system.", prompt)

    def run_specialists(
        self,
        req: ScenarioRequest,
        plan: Dict[str, List[str]],
        evidence: List[EvidenceItem],
    ) -> Dict[str, AgentOutput]:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(self._run_one, name, req, plan.get(name, []), evidence): name
                for name in AGENT_CONFIG
            }
            outputs = {}
            for future in as_completed(futures):
                outputs[futures[future]] = future.result()
            return outputs

    def _run_one(self, name: str, req: ScenarioRequest, tasks: List[str], evidence: List[EvidenceItem]) -> AgentOutput:
        if self.llm.demo_mode:
            return self._demo_agent(name, req, evidence)

        ev = "\n".join(
            f"[{e.id}] {e.title} ({e.organization}, {e.year}): {e.text}" for e in evidence
        )
        cfg = AGENT_CONFIG[name]
        schema = {
            "agent": name,
            "summary": "short summary",
            "findings": [
                {
                    "dimension": "one relevant dimension",
                    "direction": "positive|negative|mixed|uncertain",
                    "impact": 0.4,
                    "confidence": 0.7,
                    "rationale": "reasoning grounded in evidence and scenario",
                    "evidence_ids": ["source_id"],
                }
            ],
            "assumptions": ["assumption"],
        }
        user = f"""Analyze only from the {name} perspective.
Focus: {cfg['focus']}
Assigned tasks: {tasks}

Scenario:
{req.model_dump_json(indent=2)}

Retrieved evidence:
{ev}

Return only JSON matching this example shape:
{json.dumps(schema, indent=2)}

Requirements:
- Give 4-6 findings.
- impact must be between -1 and 1, where negative harms well-being and positive improves it.
- confidence must be between 0 and 1.
- Cite only evidence IDs shown above.
- Avoid pretending the future is certain.
"""
        data = self.llm.json(
            f"You are the {name} specialist in a multi-agent AI-and-well-being research system.",
            user,
        )
        return AgentOutput.model_validate(data)

    def _demo_agent(self, name: str, req: ScenarioRequest, evidence: List[EvidenceItem]) -> AgentOutput:
        a = req.automation_level / 100.0
        evidence_ids = [e.id for e in evidence[:3]]
        occupation = req.occupation.lower()
        high_routine = any(x in occupation for x in ["account", "clerk", "support", "data entry", "assistant"])
        high_judgment = any(x in occupation for x in ["doctor", "manager", "engineer", "research", "teacher", "lawyer"])
        routine_factor = 0.18 if high_routine else (-0.05 if high_judgment else 0.05)

        if name == "economic":
            findings = [
                AgentFinding(dimension="productivity", direction="positive", impact=min(0.9, 0.25 + 0.65*a), confidence=0.78, rationale="Automation can remove repetitive information-processing work and allow the same workforce to complete more tasks, if deployment quality is good.", evidence_ids=evidence_ids),
                AgentFinding(dimension="employment", direction="mixed", impact=max(-0.8, 0.10 - 0.75*a - routine_factor), confidence=0.69, rationale="Higher automation raises substitution pressure for routine tasks, while complementary tasks and new responsibilities can preserve or create work.", evidence_ids=evidence_ids),
                AgentFinding(dimension="income", direction="mixed", impact=0.18 - 0.18*a, confidence=0.55, rationale="Productivity can support higher value creation, but wage gains depend on bargaining power, skill scarcity and how benefits are distributed.", evidence_ids=evidence_ids),
                AgentFinding(dimension="equality", direction="negative", impact=-0.12 - 0.25*a, confidence=0.62, rationale="Unequal access to AI tools and reskilling can widen differences between workers who complement AI and those whose tasks are substituted.", evidence_ids=evidence_ids),
            ]
            summary = "Productivity is the clearest economic upside, while employment and distributional outcomes depend strongly on task mix and transition support."
        elif name == "social":
            findings = [
                AgentFinding(dimension="work-life balance", direction="positive", impact=0.12 + 0.34*a, confidence=0.64, rationale="Reducing repetitive work can lower workload and free time for higher-value tasks, assuming organizations do not simply increase workload targets.", evidence_ids=evidence_ids),
                AgentFinding(dimension="mental wellbeing", direction="mixed", impact=0.12 - 0.38*a, confidence=0.68, rationale="Less repetitive work can improve satisfaction, but uncertainty about job security and rapid role change can increase stress.", evidence_ids=evidence_ids),
                AgentFinding(dimension="job security", direction="negative", impact=-0.10 - 0.45*a - routine_factor, confidence=0.72, rationale="Perceived replaceability typically rises as a larger share of tasks becomes automatable.", evidence_ids=evidence_ids),
                AgentFinding(dimension="skill development", direction="positive", impact=0.18 + 0.35*a, confidence=0.70, rationale="Human roles are likely to shift toward judgment, communication, validation and domain expertise, increasing the value of reskilling.", evidence_ids=evidence_ids),
            ]
            summary = "Human well-being improves when automation removes low-value work and workers retain control, but job insecurity can offset those gains."
        elif name == "technology":
            findings = [
                AgentFinding(dimension="productivity", direction="positive", impact=0.20 + 0.55*a, confidence=0.76, rationale="Current AI systems are strongest at pattern-heavy digital tasks such as drafting, classification, summarization and code assistance.", evidence_ids=evidence_ids),
                AgentFinding(dimension="employment", direction="mixed", impact=0.08 - 0.40*a, confidence=0.66, rationale="Task automation does not imply full occupation replacement; many roles combine automatable digital tasks with context, accountability and interpersonal work.", evidence_ids=evidence_ids),
                AgentFinding(dimension="skills", direction="positive", impact=0.18 + 0.25*a, confidence=0.69, rationale="AI adoption increases the value of problem framing, verification, domain expertise and effective human-AI collaboration.", evidence_ids=evidence_ids),
                AgentFinding(dimension="mental wellbeing", direction="uncertain", impact=0.0, confidence=0.45, rationale="Technical capability alone does not determine worker well-being; organizational design and deployment choices are decisive.", evidence_ids=evidence_ids),
            ]
            summary = "The technically realistic unit of analysis is the task, not the whole job; augmentation and automation will often coexist."
        else:
            findings = [
                AgentFinding(dimension="fairness", direction="negative", impact=-0.12 - 0.25*a, confidence=0.70, rationale="AI-mediated evaluation or allocation can reproduce bias when data, metrics or oversight are weak.", evidence_ids=evidence_ids),
                AgentFinding(dimension="privacy", direction="negative", impact=-0.10 - 0.28*a, confidence=0.73, rationale="Workplace AI can expand data collection and monitoring, creating privacy and surveillance concerns.", evidence_ids=evidence_ids),
                AgentFinding(dimension="equality", direction="mixed", impact=-0.05 - 0.22*a, confidence=0.62, rationale="Benefits may concentrate among workers and organizations with better access to models, data, compute and training.", evidence_ids=evidence_ids),
                AgentFinding(dimension="mental wellbeing", direction="negative", impact=-0.05 - 0.18*a, confidence=0.57, rationale="Opaque automated decisions and constant monitoring can reduce autonomy and trust if governance is poor.", evidence_ids=evidence_ids),
            ]
            summary = "Governance quality is a major swing factor: privacy, fairness, accountability and meaningful human oversight can materially change well-being outcomes."

        return AgentOutput(agent=name, summary=summary, findings=findings, assumptions=["Automation percentage is treated as task exposure, not guaranteed job loss.", "Scores describe the stated scenario rather than a certain forecast."])

    def critique(self, outputs: Dict[str, AgentOutput], evidence: List[EvidenceItem]) -> CriticOutput:
        if self.llm.demo_mode:
            concerns = [
                "The scenario score is sensitive to how automation is implemented inside organizations.",
                "Evidence about long-run employment effects is less certain than evidence about near-term task change and productivity.",
                "Numeric scores are structured decision aids, not measured probabilities or forecasts.",
            ]
            conflicts = []
            econ = outputs["economic"]
            social = outputs["social"]
            if any(f.dimension == "productivity" and f.impact > 0.3 for f in econ.findings) and any(f.dimension == "job security" and f.impact < -0.2 for f in social.findings):
                conflicts.append("Economic productivity gains coexist with social concerns about job security; both should remain visible in the final conclusion.")
            return CriticOutput(
                supported_claims=["Task-level automation can increase productivity.", "Outcomes depend on reskilling, governance and human oversight."],
                concerns=concerns,
                conflicts=conflicts,
                revision_guidance=["Use conditional language.", "Do not convert task exposure directly into predicted job losses.", "Keep positive and negative dimensions separate before computing the overall score."],
            )

        payload = {k: v.model_dump() for k, v in outputs.items()}
        ev_ids = [e.id for e in evidence]
        data = self.llm.json(
            "You are a skeptical critic. Check a multi-agent future well-being analysis for unsupported certainty, conflicts and weak evidence.",
            f"Agent outputs:\n{json.dumps(payload)}\nAllowed evidence IDs: {ev_ids}\nReturn JSON with supported_claims, concerns, conflicts, revision_guidance, each as a list of strings.",
        )
        return CriticOutput.model_validate(data)
