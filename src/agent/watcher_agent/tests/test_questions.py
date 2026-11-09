"""Tests for triage question building."""

from agent.watcher_agent.context import TriageContext
from agent.watcher_agent.questions import build_triage_batch


def _sample_alarm():
    return {
        "alert_id": "ALR-CH6-001",
        "equipment_id": "Chiller 6",
        "rule_id": "RULE_CH_FLOW_LOW",
        "severity": 3,
        "description": "Condenser water flow below threshold",
        "sensor_snapshot": {"Chiller 6 Condenser Water Flow": 42.1},
        "alarm_count_7d": 3,
        "previous_repair_rate": 0.12,
    }


def _sample_context():
    return TriageContext(
        equipment_class="chiller",
        failure_modes=["condenser water-side fouling", "refrigerant leak"],
        failure_codes=[
            {"code": "FC004", "description": "fluid leak observed"},
            {"code": "FC006", "description": "overheating"},
        ],
        open_work_orders=[
            {"wonum": "1000045", "description": "Investigate anomaly", "status": "WAPPR"},
        ],
        other_active_alarms=[
            {"alert_id": "ALR-CH6-002", "rule_id": "RULE_CH_EFF_DROP", "description": "Efficiency drop"},
        ],
    )


def test_build_triage_batch_produces_6_questions():
    batch = build_triage_batch(_sample_alarm(), _sample_context())
    assert batch.alarm_id == "ALR-CH6-001"
    assert len(batch.requests) == 6


def test_question_types():
    batch = build_triage_batch(_sample_alarm(), _sample_context())
    types = [r.question_type for r in batch.requests]
    assert types == ["multiple_choice", "multiple_choice", "multiple_choice", "rating", "yes_no", "yes_no"]


def test_action_question_has_4_options():
    batch = build_triage_batch(_sample_alarm(), _sample_context())
    action_q = batch.requests[0]
    assert action_q.question_id == "ALR-CH6-001_action"
    assert len(action_q.options) == 4
    labels = {o.label for o in action_q.options}
    assert labels == {"ignore", "keep_watching", "wake_investigator", "alert_human"}


def test_failure_mode_options_from_context():
    batch = build_triage_batch(_sample_alarm(), _sample_context())
    fm_q = batch.requests[1]
    assert fm_q.question_id == "ALR-CH6-001_failure_mode"
    labels = [o.label for o in fm_q.options]
    assert "condenser water-side fouling" in labels
    assert "refrigerant leak" in labels


def test_urgency_rating_bounds():
    batch = build_triage_batch(_sample_alarm(), _sample_context())
    urgency_q = batch.requests[3]
    assert urgency_q.question_type == "rating"
    assert urgency_q.rating_min == 1
    assert urgency_q.rating_max == 5


def test_context_includes_alarm_info():
    batch = build_triage_batch(_sample_alarm(), _sample_context())
    ctx = batch.requests[0].context
    assert ctx["alarm"]["alert_id"] == "ALR-CH6-001"
    assert ctx["equipment_class"] == "chiller"
    assert len(ctx["open_work_orders"]) == 1
    assert len(ctx["other_active_alarms"]) == 1
