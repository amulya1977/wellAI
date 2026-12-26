from __future__ import annotations

from collections import defaultdict
from typing import Dict

from backend.app.models import AgentOutput, ScoreCard


DIMENSION_MAP = {
    "employment": "employment",
    "job security": "employment",
    "jobs": "employment",
    "income": "income",
    "salary": "income",
    "wages": "income",
    "productivity": "productivity",
    "mental wellbeing": "mental_wellbeing",
    "mental well-being": "mental_wellbeing",
    "stress": "mental_wellbeing",
    "work life balance": "work_life_balance",
    "work-life balance": "work_life_balance",
    "skills": "skill_development",
    "skill development": "skill_development",
    "reskilling": "skill_development",
    "fairness": "equality_fairness",
    "equality": "equality_fairness",
    "inequality": "equality_fairness",
    "privacy": "equality_fairness",
}

TARGETS = [
    "employment",
    "income",
    "productivity",
    "mental_wellbeing",
    "work_life_balance",
    "skill_development",
    "equality_fairness",
]


def normalize_dimension(name: str) -> str | None:
    key = name.strip().lower()
    if key in DIMENSION_MAP:
        return DIMENSION_MAP[key]
    for phrase, target in DIMENSION_MAP.items():
        if phrase in key:
            return target
    return None


def compute_scores(outputs: Dict[str, AgentOutput]) -> ScoreCard:
    weighted = defaultdict(float)
    weights = defaultdict(float)

    for output in outputs.values():
        for finding in output.findings:
            target = normalize_dimension(finding.dimension)
            if not target:
                continue
            w = max(0.15, finding.confidence)
            weighted[target] += finding.impact * w
            weights[target] += w

    scores = {}
    for target in TARGETS:
        if weights[target] == 0:
            scores[target] = 5.0
        else:
            avg = weighted[target] / weights[target]
            scores[target] = round(max(0.0, min(10.0, 5.0 + 5.0 * avg)), 1)

    dimension_weights = {
        "employment": 0.18,
        "income": 0.12,
        "productivity": 0.15,
        "mental_wellbeing": 0.18,
        "work_life_balance": 0.12,
        "skill_development": 0.12,
        "equality_fairness": 0.13,
    }
    overall = round(sum(scores[k] * dimension_weights[k] for k in TARGETS), 1)

    if overall >= 7.5:
        label = "Strongly positive, with important conditions"
    elif overall >= 6.0:
        label = "Moderately positive"
    elif overall >= 4.5:
        label = "Mixed / balanced"
    elif overall >= 3.0:
        label = "Moderately negative"
    else:
        label = "High well-being risk"

    return ScoreCard(**scores, overall=overall, label=label)
