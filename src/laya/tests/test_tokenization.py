"""Tests for Laya input serialization."""

from jev.models import ChoiceOption, DecisionRequest
from laya.tokenization import serialize_request


def _mc_request():
    return DecisionRequest(
        question_id="ALR-CH6-001_action",
        question_text="What action should be taken?",
        question_type="multiple_choice",
        options=[
            ChoiceOption(label="ignore", description="No action"),
            ChoiceOption(label="wake_investigator", description="Escalate"),
        ],
        context={
            "alarm": {
                "equipment_id": "Chiller 6",
                "rule_id": "RULE_CH_FLOW_LOW",
                "severity": 3,
                "alarm_count_7d": 2,
                "previous_repair_rate": 0.12,
                "sensor_snapshot": {"Flow": 42.1},
            },
            "equipment_class": "chiller",
            "open_work_orders": [],
            "other_active_alarms": [],
        },
    )


def test_serialize_contains_question():
    text = serialize_request(_mc_request())
    assert "[QUESTION]" in text
    assert "What action should be taken?" in text


def test_serialize_contains_type():
    text = serialize_request(_mc_request())
    assert "[TYPE] multiple_choice" in text


def test_serialize_contains_options():
    text = serialize_request(_mc_request())
    assert "ignore: No action" in text
    assert "wake_investigator: Escalate" in text


def test_serialize_contains_equipment():
    text = serialize_request(_mc_request())
    assert "[EQUIPMENT] chiller" in text


def test_serialize_rating():
    req = DecisionRequest(
        question_id="q1",
        question_text="How urgent?",
        question_type="rating",
        rating_min=1,
        rating_max=5,
    )
    text = serialize_request(req)
    assert "[RANGE] 1-5" in text


def test_serialize_yes_no():
    req = DecisionRequest(
        question_id="q1",
        question_text="Covered?",
        question_type="yes_no",
    )
    text = serialize_request(req)
    assert "[OPTIONS] yes | no" in text
