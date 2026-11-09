"""Tests for jev.models serialization."""

from jev.models import ChoiceOption, DecisionRequest, DecisionResult, TriageBatch, TriageVerdict


def test_decision_request_multiple_choice():
    req = DecisionRequest(
        question_id="q1",
        question_text="What action?",
        question_type="multiple_choice",
        options=[
            ChoiceOption(label="ignore", description="No action"),
            ChoiceOption(label="alert", description="Alert human"),
        ],
    )
    assert req.question_type == "multiple_choice"
    assert len(req.options) == 2
    d = req.model_dump()
    assert d["question_id"] == "q1"


def test_decision_request_rating():
    req = DecisionRequest(
        question_id="q2",
        question_text="How urgent?",
        question_type="rating",
        rating_min=1,
        rating_max=5,
    )
    assert req.rating_min == 1
    assert req.rating_max == 5
    assert req.options is None


def test_decision_result_roundtrip():
    result = DecisionResult(
        question_id="q1",
        chosen="alert",
        probabilities={"ignore": 0.2, "alert": 0.8},
        latency_ms=1.5,
    )
    d = result.model_dump()
    restored = DecisionResult.model_validate(d)
    assert restored.chosen == "alert"
    assert restored.probabilities["alert"] == 0.8


def test_triage_batch():
    reqs = [
        DecisionRequest(question_id="q1", question_text="Q1", question_type="yes_no"),
        DecisionRequest(question_id="q2", question_text="Q2", question_type="rating", rating_min=1, rating_max=5),
    ]
    batch = TriageBatch(alarm_id="ALR-001", requests=reqs)
    assert batch.alarm_id == "ALR-001"
    assert len(batch.requests) == 2


def test_triage_verdict():
    results = [
        DecisionResult(question_id="q1", chosen="yes"),
        DecisionResult(question_id="q2", chosen="3"),
    ]
    verdict = TriageVerdict(alarm_id="ALR-001", results=results)
    assert verdict.alarm_id == "ALR-001"
    assert len(verdict.results) == 2
