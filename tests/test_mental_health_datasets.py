from backend.app.services.mental_health import MentalHealthService


def test_dataset_catalog_has_best_sources(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    service = MentalHealthService()
    student = service.dataset_catalog("student")
    teacher = service.dataset_catalog("teacher")
    student_ids = {x["id"] for x in student}
    teacher_ids = {x["id"] for x in teacher}
    assert "student_ussq_2026" in student_ids
    assert "student_aioas_2026" in student_ids
    assert "teacher_ai_literacy_anxiety_2026" in teacher_ids
    assert "teacher_india_ai_tpack_2026" in teacher_ids
    assert "teacher_talis_2024" in teacher_ids


def test_dataset_sources_are_retrievable(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    service = MentalHealthService()
    s = service.retrieve("student", "ai", "AI job security anxiety among university students", 5)
    t = service.retrieve("teacher", "ai", "teacher AI literacy anxiety readiness", 5)
    assert any(x.id == "student_ai_occupational_anxiety_dataset_2026" for x in s)
    assert any(x.id in {"teacher_ai_literacy_anxiety_dataset_2026", "india_teacher_ai_tpack_readiness_2026"} for x in t)
