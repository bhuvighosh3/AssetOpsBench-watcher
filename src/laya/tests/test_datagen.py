"""Tests for synthetic data generation."""

from laya.datagen.synthetic_alarms import generate_synthetic_alarms
from laya.datagen.labeler import label_alarm


def test_generate_produces_requested_count():
    alarms = generate_synthetic_alarms(n=50, seed=1)
    assert len(alarms) == 50


def test_generate_returns_tuples():
    alarms = generate_synthetic_alarms(n=5, seed=1)
    alarm, ctx = alarms[0]
    assert "alert_id" in alarm
    assert "equipment_class" in alarm
    assert hasattr(ctx, "failure_modes")


def test_generate_covers_multiple_classes():
    alarms = generate_synthetic_alarms(n=200, seed=1)
    classes = {a[0]["equipment_class"] for a in alarms}
    assert len(classes) >= 3


def test_generate_deterministic():
    a = generate_synthetic_alarms(n=10, seed=42)
    b = generate_synthetic_alarms(n=10, seed=42)
    assert [x[0]["alert_id"] for x in a] == [x[0]["alert_id"] for x in b]


def test_labeler_produces_6_pairs():
    alarms = generate_synthetic_alarms(n=1, seed=1)
    alarm, ctx = alarms[0]
    pairs = label_alarm(alarm, ctx)
    assert len(pairs) == 6


def test_labeler_results_have_probabilities():
    alarms = generate_synthetic_alarms(n=1, seed=1)
    alarm, ctx = alarms[0]
    pairs = label_alarm(alarm, ctx)
    for req, result in pairs:
        assert result.chosen
        assert len(result.probabilities) > 0
        total = sum(result.probabilities.values())
        assert 0.95 < total < 1.05
