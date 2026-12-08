"""Tests for the OpenAI Decisions API backend, with a fake HTTP client (no network)."""

from __future__ import annotations

import asyncio
import json

import pytest

from jev.models import ChoiceOption, DecisionRequest
from jev.openai_decisions_backend import (
    OpenAIDecisionsBackend, build_question, jev_state, parse_answer,
)

CTX = {
    "alarm": {"alert_id": "A1", "equipment_id": "Chiller 6", "rule_id": "R1", "severity": 3,
              "description": "Flow low", "sensor_snapshot": {"flow": 1.0},
              "alarm_count_7d": 2, "previous_repair_rate": 0.1},
    "equipment_class": "chiller",
    "open_work_orders": [{"description": "Clean condenser", "status": "open"}],
    "other_active_alarms": [],
    "benchmark_state": "STRANDS STATE WITH RULES",
}


def req(qid, qtype, **kw):
    if qtype == "multiple_choice" and "options" not in kw:
        kw["options"] = [ChoiceOption(label=x) for x in ["ignore", "keep_watching", "wake_investigator", "alert_human"]]
    if qtype == "rating":
        kw.setdefault("rating_min", 1)
        kw.setdefault("rating_max", 5)
    return DecisionRequest(question_id=qid, question_text=f"Q {qid}?", question_type=qtype, context=CTX, **kw)


class FakeResp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeHTTP:
    """Returns queued responses; records payloads."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.payloads = []

    async def post(self, path, json=None):
        assert path == "/decisions"
        self.payloads.append(json)
        return self.responses.pop(0)

    async def aclose(self):
        pass


def full_answer_body():
    return {
        "model": "gpt-6-luna",
        "answers": [
            {"type": "choice", "name": "A1_action", "choice": "wake_investigator", "confidence": 0.8,
             "probabilities": [{"value": "ignore", "probability": 0.05}, {"value": "keep_watching", "probability": 0.15},
                               {"value": "wake_investigator", "probability": 0.7},
                               {"value": "alert_human", "probability": 0.1}]},
            {"type": "score", "name": "A1_urgency", "score": 2.4, "confidence": 0.6,
             "probabilities": [{"label": "1", "value": 0, "probability": 0.0},
                               {"label": "2", "value": 1, "probability": 0.1},
                               {"label": "3", "value": 2, "probability": 0.45},
                               {"label": "4", "value": 3, "probability": 0.4},
                               {"label": "5", "value": 4, "probability": 0.05}]},
            {"type": "predicate", "name": "A1_covered_by_wo", "probability": 0.83},
        ],
        "usage": {"input_tokens": 1200, "output_tokens": 0, "total_tokens": 1200},
    }


def run(c):
    return asyncio.run(c)


def test_question_mapping():
    q = build_question(req("a", "multiple_choice"))
    assert q["type"] == "choice" and q["name"] == "a" and [c["value"] for c in q["choices"]][0] == "ignore"
    fc = build_question(req("fc", "multiple_choice", options=[ChoiceOption(label="FC001"), ChoiceOption(label="FC004")]))
    from jev.strands_backend import _FC_LABELS

    assert fc["choices"][1] == {"value": "FC004", "description": _FC_LABELS["FC004"]}
    s = build_question(req("u", "rating"))
    assert s["type"] == "score" and [lv["label"] for lv in s["levels"]] == ["1", "2", "3", "4", "5"]
    assert build_question(req("y", "yes_no"))["type"] == "predicate"


def test_parse_choice_score_predicate_refusal():
    body = full_answer_body()
    c, p, r = parse_answer(req("a", "multiple_choice"), body["answers"][0])
    assert c == "wake_investigator" and p["wake_investigator"] == pytest.approx(0.7) and not r
    # chosen is the most likely level (3), not round(2.4) = 2
    c, p, _ = parse_answer(req("u", "rating"), body["answers"][1])
    assert c == "3" and sum(p.values()) == pytest.approx(1.0)
    c, p, _ = parse_answer(req("y", "yes_no"), body["answers"][2])
    assert c == "yes" and p == {"yes": 0.83, "no": 0.17}
    c, p, r = parse_answer(req("a", "multiple_choice"), {"type": "refusal", "name": "a"})
    assert r and p["ignore"] == pytest.approx(0.25)


def test_choice_without_probabilities_falls_back_to_one_hot():
    c, p, _ = parse_answer(req("a", "multiple_choice"), {"type": "choice", "choice": "alert_human", "confidence": 0.9})
    assert c == "alert_human" and p["alert_human"] == 1.0


def test_batch_one_call_jev_input_and_usage():
    http = FakeHTTP([FakeResp(200, full_answer_body())])
    b = OpenAIDecisionsBackend(input_style="jev", http_client=http)
    out = run(b.decide_batch([req("A1_action", "multiple_choice"), req("A1_urgency", "rating"),
                              req("A1_covered_by_wo", "yes_no")]))
    assert [r.chosen for r in out] == ["wake_investigator", "3", "yes"]
    payload = http.payloads[0]
    assert payload["model"] == "gpt-6-luna" and len(payload["questions"]) == 3
    assert json.loads(payload["input"].split("\n", 1)[1]) == json.loads(json.dumps(jev_state(CTX)))
    assert "RULES" not in payload["input"]
    assert b.usage == {"calls": 1, "prompt_tokens": 1200, "completion_tokens": 0}
    assert b.diagnostics[0]["refusals"] == []


def test_rules_style_uses_strands_state():
    http = FakeHTTP([FakeResp(200, full_answer_body())])
    b = OpenAIDecisionsBackend(input_style="rules", http_client=http)
    run(b.decide_batch([req("A1_action", "multiple_choice")]))
    assert http.payloads[0]["input"] == "STRANDS STATE WITH RULES"


def test_retries_then_succeeds(monkeypatch):
    async def no_sleep(_):
        return None

    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    http = FakeHTTP([FakeResp(429, {"error": "rate"}), FakeResp(503, {}), FakeResp(200, full_answer_body())])
    b = OpenAIDecisionsBackend(http_client=http)
    out = run(b.decide_batch([req("A1_action", "multiple_choice")]))
    assert out[0].chosen == "wake_investigator" and len(http.payloads) == 3


def test_client_error_is_raised_with_message():
    http = FakeHTTP([FakeResp(400, {"error": {"message": "bad question"}})])
    b = OpenAIDecisionsBackend(http_client=http)
    with pytest.raises(RuntimeError, match="400"):
        run(b.decide_batch([req("A1_action", "multiple_choice")]))


def test_factory():
    from jev.factory import make_decision_backend

    assert make_decision_backend("openai-decisions").provider_name == "openai-decisions"
    assert make_decision_backend("openai-decisions-rules").provider_name == "openai-decisions-rules"
