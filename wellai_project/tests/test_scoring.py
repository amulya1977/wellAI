from backend.app.models import AgentFinding, AgentOutput
from backend.app.services.scoring import compute_scores


def test_positive_productivity_moves_score_above_neutral():
    outputs = {
        "economic": AgentOutput(
            agent="economic",
            summary="test",
            findings=[
                AgentFinding(
                    dimension="productivity",
                    direction="positive",
                    impact=0.8,
                    confidence=1.0,
                    rationale="test",
                    evidence_ids=[],
                )
            ],
        )
    }
    scores = compute_scores(outputs)
    assert scores.productivity > 5.0
    assert 0 <= scores.overall <= 10
