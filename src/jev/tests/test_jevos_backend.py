"""Tests for the jevos backend with a fake /v1/systemone server (no network)."""

from __future__ import annotations

import asyncio

import pytest

from jev.jevos_backend import JevosDecisionBackend, normalize_answer
from jev.models import ChoiceOption, DecisionRequest

CTX = {"benchmark_state": "STATE TEXT", "alarm": {"alert_id": "A1"}, "equipment_class": "chiller"}
LEVELS = ["1 routine", "2 low", "3 moderate", "4 high", "5 critical"]


def req(qid, qtype, **kw):
    if qtype == "multiple_choice" and "options" not in kw:
        kw["options"] = [ChoiceOption(label=x) for x in ["ignore", "keep_watching", "wake_investigator", "alert_human"]]
    if qtype == "rating":
        kw.update(rating_min=1, rating_max=5)
    return DecisionRequest(question_id=qid, question_text="?", question_type=qtype, context=CTX, **kw)


@pytest.mark.parametrize("probs", [
    {"ignore": 0.1, "keep_watching": 0.2, "wake_investigator": 0.6, "alert_human": 0.1},
    [{"label": "ignore", "probability": 0.1}, {"label": "keep_watching", "probability": 0.2},
     {"label": "wake_investigator", "probability": 0.6}, {"label": "alert_human", "probability": 0.1}],
    [{"option": "wake_investigator", "p": 0.6}, {"option": "ignore", "p": 0.4}],
    [0.1, 0.2, 0.6, 0.1],
])
def test_choice_formats(probs):
    chosen, p, missing = normalize_answer(req("a", "multiple_choice"),
                                          {"type": "choice", "choice": "wake_investigator", "probabilities": probs})
    assert chosen == "wake_investigator" and not missing
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("probs", [
    {"1 routine": 0.05, "2 low": 0.15, "3 moderate": 0.6, "4 high": 0.15, "5 critical": 0.05},  # level text
    {"0": 0.05, "1": 0.15, "2": 0.6, "3": 0.15, "4": 0.05},                                       # zero-based
    {"1": 0.05, "2": 0.15, "3": 0.6, "4": 0.15, "5": 0.05},                                       # labels
    [0.05, 0.15, 0.6, 0.15, 0.05],                                                                 # aligned list
])
def test_score_formats_all_map_to_level_3(probs):
    chosen, p, _ = normalize_answer(req("u", "rating"), {"type": "score", "score": 2.0, "probabilities": probs}, LEVELS)
    assert chosen == "3" and p["3"] == pytest.approx(0.6)


def test_score_without_probabilities_uses_score():
    chosen, p, _ = normalize_answer(req("u", "rating"), {"type": "score", "score": 3.2}, LEVELS)
    assert chosen == "3" and p["3"] == 1.0


def test_noul_and_missing():
    chosen, p, _ = normalize_answer(req("y", "yes_no"), {"type": "noul", "noul": 0.8})
    assert chosen == "yes" and p == {"yes": 0.8, "no": pytest.approx(0.2)}
    chosen, p, missing = normalize_answer(req("a", "multiple_choice"), None)
    assert missing and p["ignore"] == 0.25


class _Resp:
    def __init__(self, body):
        self._b = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._b


class _FakeServer:
    def __init__(self):
        self.payloads = []

    async def post(self, path, json=None):
        assert path == "/v1/systemone"
        self.payloads.append(json)
        return _Resp({"model": "jevos-v5", "answers": {
            "A1_action": {"type": "choice", "choice": "keep_watching",
                          "probabilities": {"keep_watching": 0.7, "ignore": 0.3}},
            "A1_urgency": {"type": "score", "score": 1.0,
                           "probabilities": [{"label": lv, "probability": p} for lv, p in zip(LEVELS, [.1, .7, .1, .05, .05])]},
        }})

    async def aclose(self):
        pass


def test_backend_end_to_end():
    b = JevosDecisionBackend()
    server = _FakeServer()
    b._client = server
    out = asyncio.run(b.decide_batch([req("A1_action", "multiple_choice"), req("A1_urgency", "rating"),
                                      req("A1_covered_by_wo", "yes_no")]))
    assert [r.chosen for r in out] == ["keep_watching", "2", "yes"]  # missing noul -> uniform, labels[0]="yes"
    assert b.missing_answers == 1 and b.model_name == "jevos-v5"
    pl = server.payloads[0]
    assert pl["model"] == "jev-latest" and pl["state"] == "STATE TEXT"
    assert pl["questions"]["A1_urgency"] == {"instructions": "?", "type": "score", "criteria": LEVELS}
    assert pl["questions"]["A1_covered_by_wo"]["type"] == "noul"


def test_factory():
    from jev.factory import make_decision_backend

    assert make_decision_backend("jevos").provider_name == "jevos"
