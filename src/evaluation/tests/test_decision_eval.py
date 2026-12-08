"""Tests for decision_eval's probability normalization and benchmark-state hook."""

from __future__ import annotations

import pytest

from jev.models import ChoiceOption, DecisionRequest, DecisionResult

decision_eval = pytest.importorskip("evaluation.decision_eval")


def _rating():
    return DecisionRequest(question_id="urgency", question_text="?", question_type="rating",
                           rating_min=1, rating_max=5, context={})


def _res(probs, chosen="3"):
    return DecisionResult(question_id="urgency", chosen=chosen, probabilities=probs, latency_ms=1.0)


def test_zero_based_score_indices_map_to_labels():
    p = decision_eval.normalize_probs(_rating(), _res({"0": 0.1, "1": 0.2, "2": 0.3, "3": 0.4, "4": 0.0}))
    assert p == pytest.approx({"1": 0.1, "2": 0.2, "3": 0.3, "4": 0.4, "5": 0.0})


def test_label_keys_kept_and_renormalized():
    p = decision_eval.normalize_probs(_rating(), _res({"1": 1.0, "5": 1.0}))
    assert p["1"] == pytest.approx(0.5) and p["5"] == pytest.approx(0.5)


def test_missing_probabilities_fall_back_to_chosen():
    p = decision_eval.normalize_probs(_rating(), _res({}, chosen="4"))
    assert p["4"] == 1.0 and sum(p.values()) == 1.0


def test_choice_list_format():
    req = DecisionRequest(question_id="a", question_text="?", question_type="multiple_choice",
                          options=[ChoiceOption(label="x"), ChoiceOption(label="y")], context={})
    res = DecisionResult(question_id="a", chosen="y", probabilities={"x": 0.2, "y": 0.6}, latency_ms=1.0)
    assert decision_eval.normalize_probs(req, res) == pytest.approx({"x": 0.25, "y": 0.75})


def test_benchmark_state_hook():
    class B:
        def _build_state(self, req):
            return "built"

    b = B()
    decision_eval.use_benchmark_state(b)
    with_state = DecisionRequest(question_id="q", question_text="?", question_type="yes_no",
                                 context={"benchmark_state": "EXACT"})
    without = DecisionRequest(question_id="q", question_text="?", question_type="yes_no", context={})
    assert b._build_state(with_state) == "EXACT" and b._build_state(without) == "built"
