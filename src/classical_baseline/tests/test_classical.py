"""Tests for the classical baselines (features, training, Watcher backend)."""

from __future__ import annotations

import asyncio

import pytest

from classical_baseline.features import featurize

CTX = {
    "alarm": {"alert_id": "A1", "equipment_id": "Chiller 6", "rule_id": "RULE_CH_FLOW_LOW",
              "severity": 4, "state": "active", "description": "Condenser water flow low",
              "alarm_count_7d": 6, "previous_repair_rate": 0.1},
    "equipment_class": "chiller",
    "open_work_orders": [{"description": "Inspect condenser water flow", "status": "open",
                          "equipment_id": "Chiller 6", "failurecode": "FC004"}],
    "other_active_alarms": [{"alert_id": "A0", "description": "Chiller efficiency low",
                             "equipment_id": "Chiller 6"}],
}


def test_features():
    f = featurize(CTX)
    assert f["severity"] == 4 and f["severity_ge4"] == 1.0 and f["nuisance"] == 1.0
    assert f["state=active"] == 1.0 and f["eq_class=chiller"] == 1.0 and f["rule=RULE_CH_FLOW_LOW"] == 1.0
    assert f["wo_has_failurecode"] == 1.0 and f["wo_same_equipment"] == 1.0
    assert f["wo_desc_overlap"] >= 2  # "condenser", "water", "flow"
    assert f["n_other_same_equipment"] == 1.0
    assert not any(k.startswith("desc=alarm") for k in f)


def test_features_handle_missing_fields():
    f = featurize({"alarm": {}})
    assert f["severity"] == 0 and f["has_work_order"] == 0.0 and f["n_other_alarms"] == 0.0


def test_train_and_backend_end_to_end(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("laya.datagen.synthetic_alarms")
    from classical_baseline.backend import ClassicalDecisionBackend, head_for
    from classical_baseline.train import train
    from jev.models import ChoiceOption, DecisionRequest

    ckpt = train("logreg", data_dir=str(tmp_path / "data"), n_alarms=300, seed=1, out=str(tmp_path / "lr"))
    b = ClassicalDecisionBackend(kind="logreg", checkpoint_path=ckpt)
    reqs = [
        DecisionRequest(question_id="A1_action", question_text="?", question_type="multiple_choice",
                        options=[ChoiceOption(label=x) for x in ["ignore", "keep_watching",
                                                                 "wake_investigator", "alert_human"]],
                        context=CTX),
        DecisionRequest(question_id="A1_failure_mode", question_text="?", question_type="multiple_choice",
                        options=[ChoiceOption(label="never seen mode"), ChoiceOption(label="other unseen")],
                        context=CTX),
        DecisionRequest(question_id="A1_urgency", question_text="?", question_type="rating",
                        rating_min=1, rating_max=5, context=CTX),
        DecisionRequest(question_id="A1_covered_by_wo", question_text="?", question_type="yes_no", context=CTX),
    ]
    out = asyncio.run(b.decide_batch(reqs))
    assert [r.question_id for r in out] == [r.question_id for r in reqs]
    for r in out:
        assert sum(r.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert out[1].probabilities == {"never seen mode": 0.5, "other unseen": 0.5}  # unseen -> uniform
    assert head_for("A1_same_root_cause") == "same_root_cause"


def test_factory_providers():
    from jev.factory import make_decision_backend

    assert make_decision_backend("logreg").provider_name == "logreg"
    assert make_decision_backend("gboost").provider_name == "gboost"
