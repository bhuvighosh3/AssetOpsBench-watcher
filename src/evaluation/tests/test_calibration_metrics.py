"""Tests for calibration metrics, synthetic scoring and the shared benchmark loader."""

from __future__ import annotations

import math

import pytest

from evaluation import calibration, strands_benchmark, synthetic_metrics


def test_perfect_and_worst_brier():
    assert calibration.brier([({"a": 1.0, "b": 0.0}, "a")]) == 0.0
    assert calibration.brier([({"a": 0.0, "b": 1.0}, "a")]) == 2.0


def test_log_loss_and_skip_unknown_labels():
    pairs = [({"a": 0.5, "b": 0.5}, "a"), ({"a": 0.5, "b": 0.5}, "unknown")]
    assert calibration.log_loss(pairs) == pytest.approx(math.log(2))
    assert calibration.summarize({"q": pairs})["per_question"]["q"]["n"] == 1


def test_ece_zero_when_confidence_matches_accuracy():
    pairs = [({"a": 0.75, "b": 0.25}, "a")] * 3 + [({"a": 0.75, "b": 0.25}, "b")]
    assert calibration.ece(pairs) == pytest.approx(0.0)


def test_synthetic_score_and_missed_escalations():
    recs, dists = [], []
    for true, pred in [("alert_human", "keep_watching"), ("wake_investigator", "wake_investigator"),
                       ("ignore", "ignore"), ("keep_watching", "alert_human")]:
        labels = {h: "yes" for h in synthetic_metrics.HEADS}
        labels["action"] = true
        recs.append({"labels": labels})
        d = {h: {"yes": 0.9, "no": 0.1} for h in synthetic_metrics.HEADS}
        d["action"] = {a: (0.7 if a == pred else 0.1) for a in
                       ["ignore", "keep_watching", "wake_investigator", "alert_human"]}
        dists.append(d)
    s = synthetic_metrics.score(recs, dists)
    assert s["per_head"]["action"]["accuracy"] == 0.5
    assert s["action"]["missed_escalation_rate"] == 0.5
    assert s["action"]["escalation_rate_pred"] == 0.5
    assert s["per_head"]["covered_by_wo"]["accuracy"] == 1.0


def test_benchmark_45_and_legacy_8():
    bench = strands_benchmark.load()
    assert len(bench.ALARMS) == 45 and set(bench.ALARMS) == set(bench.GROUND_TRUTHS)
    assert bench.SUFFIX == "_45"
    legacy = strands_benchmark.load(legacy=True)
    assert len(legacy.ALARMS) == 8 and legacy.SUFFIX == ""
    # the few-shot pool never overlaps the scored alarms
    assert not set(bench.DATASET["fewshot_pool"]) & set(bench.ALARMS)


def test_benchmark_requests_match_team_questions():
    bench = strands_benchmark.load()
    reqs = strands_benchmark.make_requests(bench, "ALR-P3-001", bench.ALARMS["ALR-P3-001"], "zeroshot")
    assert [r.question_id for r in reqs] == list(bench.WEIGHTS)
    assert reqs[0].question_type == "multiple_choice" and len(reqs[0].options) == 4
    assert reqs[3].question_type == "rating"
    assert "CURRENT ALARM UNDER TRIAGE" in reqs[0].context["benchmark_state"]
    assert strands_benchmark.true_labels(bench.GROUND_TRUTHS["ALR-P3-001"])["covered_by_wo"] == "yes"
    # new equipment classes get their own failure-mode options
    ahu_id = next(k for k, a in bench.ALARMS.items() if a["eq_class"] == "ahu")
    fm = strands_benchmark.make_requests(bench, ahu_id, bench.ALARMS[ahu_id])[1]
    assert "filter clogging" in [o.label for o in fm.options]
