from backend.app.models import MentalHealthAskRequest, MentalHealthPredictRequest
from backend.app.services.mental_health import MentalHealthService


def test_student_evidence_query_demo(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    service = MentalHealthService()
    result = service.ask(
        MentalHealthAskRequest(
            role="student",
            scope="both",
            question="How can AI affect student anxiety and well-being?",
            top_k=5,
        )
    )
    assert result.role == "student"
    assert len(result.evidence) >= 2
    assert result.answer
    assert "diagnosis" in result.safety_note.lower()


def test_teacher_prediction(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    service = MentalHealthService()
    result = service.predict(
        MentalHealthPredictRequest(
            role="teacher",
            features={
                "Age": 35,
                "Teaching Level": 2,
                "Sex": 2,
                "Domicile": 1,
                "Employment Status": 2,
                "STR_Mean": 3.5,
            },
        )
    )
    score = result.prediction["predicted_TSWB_mean"]
    assert 1.0 <= score <= 4.0
