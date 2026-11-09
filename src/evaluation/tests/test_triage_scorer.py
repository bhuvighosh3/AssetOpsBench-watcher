"""Tests for the triage scorer."""

import json

from evaluation.models import Scenario
from evaluation.scorers.triage import triage_scorer


def _scenario(ground_truth: dict) -> Scenario:
    return Scenario(
        id="triage_test",
        text="Triage alarm ALR-TEST-001",
        expected_answer=json.dumps(ground_truth),
        scoring_method="triage",
    )


def test_perfect_score():
    gt = {
        "action": "wake_investigator",
        "failure_mode": "condenser fouling",
        "failure_code": "FC004",
        "urgency": 3,
        "covered_by_wo": False,
        "same_root_cause": {"yes": False, "related_alarm": None},
    }
    answer = json.dumps(gt)
    result = triage_scorer(_scenario(gt), answer, "")
    assert result.passed
    assert result.score == 1.0


def test_all_wrong():
    gt = {
        "action": "wake_investigator",
        "failure_mode": "condenser fouling",
        "failure_code": "FC004",
        "urgency": 3,
        "covered_by_wo": False,
        "same_root_cause": {"yes": False, "related_alarm": None},
    }
    pred = {
        "action": "ignore",
        "failure_mode": "bearing wear",
        "failure_code": "FC001",
        "urgency": 1,
        "covered_by_wo": True,
        "same_root_cause": {"yes": True, "related_alarm": "ALR-X"},
    }
    result = triage_scorer(_scenario(gt), json.dumps(pred), "")
    assert not result.passed
    assert result.score == 0.0


def test_urgency_within_1_gets_partial():
    gt = {"urgency": 3}
    pred = {"urgency": 4}
    result = triage_scorer(_scenario(gt), json.dumps(pred), "")
    assert result.score == 0.5


def test_fuzzy_failure_mode():
    gt = {"failure_mode": "condenser water-side fouling"}
    pred = {"failure_mode": "condenser waterside fouling"}
    result = triage_scorer(_scenario(gt), json.dumps(pred), "")
    assert result.score > 0.8


def test_unparseable_answer():
    gt = {"action": "ignore"}
    result = triage_scorer(_scenario(gt), "not json at all", "")
    assert not result.passed
    assert result.score == 0.0


def test_details_contain_field_scores():
    gt = {"action": "ignore", "urgency": 2}
    pred = {"action": "ignore", "urgency": 2}
    result = triage_scorer(_scenario(gt), json.dumps(pred), "")
    assert "field_scores" in result.details
    assert result.details["field_scores"]["action"]["score"] == 1.0
