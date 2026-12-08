"""Tests for the OpenAI decision backend, using a fake OpenAI client (no network)."""

from __future__ import annotations

import asyncio
import json
import math
import re
from types import SimpleNamespace as NS

import pytest

from jev.models import ChoiceOption, DecisionRequest
from jev.openai_backend import OpenAIDecisionBackend, letter_probabilities


# ---------------------------------------------------------------------------
# Fake client
# ---------------------------------------------------------------------------


class FakeCompletions:
    """Mimics client.chat.completions.create for the two call shapes we use."""

    def __init__(self, letter_logprobs=None, json_answer=None, text="A"):
        self.letter_logprobs = letter_logprobs  # list[(token, prob)] or callable(prompt)->list
        self.json_answer = json_answer          # dict or callable(schema)->dict
        self.text = text
        self.calls: list[dict] = []

    async def create(self, **kw):
        self.calls.append(kw)
        usage = NS(prompt_tokens=100, completion_tokens=1)
        if kw.get("logprobs"):
            prompt = kw["messages"][-1]["content"]
            lps = self.letter_logprobs(prompt) if callable(self.letter_logprobs) else self.letter_logprobs
            top = [NS(token=t, logprob=math.log(p)) for t, p in (lps or [])]
            lp = NS(content=[NS(top_logprobs=top)]) if lps else None
            first = lps[0][0] if lps else self.text
            return NS(choices=[NS(message=NS(content=first), logprobs=lp)], usage=usage)
        schema = kw["response_format"]["json_schema"]
        ans = self.json_answer(schema) if callable(self.json_answer) else self.json_answer
        return NS(choices=[NS(message=NS(content=json.dumps(ans)), logprobs=None)], usage=usage)


def fake_client(**kw):
    comp = FakeCompletions(**kw)
    return NS(chat=NS(completions=comp)), comp


def _req(qid="q_action", qtype="multiple_choice", options=None, **kw):
    if qtype == "multiple_choice" and options is None:
        options = [ChoiceOption(label=x) for x in ["ignore", "keep_watching", "wake_investigator", "alert_human"]]
    return DecisionRequest(
        question_id=qid, question_text="What action?", question_type=qtype,
        options=options, context={"benchmark_state": "ALARM STATE"}, **kw,
    )


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# letter_probabilities
# ---------------------------------------------------------------------------


def test_letter_probabilities_merges_variants_and_renormalises():
    probs, mass = letter_probabilities(
        [("C", math.log(0.6)), (" C", math.log(0.1)), ("B", math.log(0.2)), ("The", math.log(0.1))], 4
    )
    assert mass == pytest.approx(0.9)
    assert probs["C"] == pytest.approx(0.7 / 0.9, abs=1e-4)
    assert probs["B"] == pytest.approx(0.2 / 0.9, abs=1e-4)
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs["D"] > 0  # floored, so log loss stays finite


def test_letter_probabilities_ignores_out_of_range_letters():
    probs, mass = letter_probabilities([("E", math.log(0.5)), ("A", math.log(0.5))], 2)
    assert mass == pytest.approx(0.5)
    assert probs["A"] == pytest.approx(1.0, abs=1e-4)


def test_letter_probabilities_empty():
    assert letter_probabilities([], 3) == ({}, 0.0)


# ---------------------------------------------------------------------------
# logprobs mode
# ---------------------------------------------------------------------------


def test_logprobs_mode_maps_letters_back_to_labels():
    client, comp = fake_client(letter_logprobs=[("C", 0.7), ("B", 0.2), ("A", 0.1)])
    b = OpenAIDecisionBackend(model="m", mode="logprobs", client=client)
    res = run(b.decide(_req()))
    assert res.chosen == "wake_investigator"
    assert res.probabilities["wake_investigator"] == pytest.approx(0.7, abs=1e-3)
    assert list(res.probabilities) == ["ignore", "keep_watching", "wake_investigator", "alert_human"]
    call = comp.calls[0]
    assert call["max_tokens"] == 1 and call["logprobs"] is True and call["top_logprobs"] == 20
    assert "ALARM STATE" in call["messages"][-1]["content"]
    assert b.usage == {"calls": 1, "prompt_tokens": 100, "completion_tokens": 1}


def test_logprobs_yes_no_and_rating():
    client, _ = fake_client(letter_logprobs=[("B", 0.8), ("A", 0.2)])
    b = OpenAIDecisionBackend(model="m", client=client)
    yn = run(b.decide(_req("q_wo", "yes_no")))
    assert yn.chosen == "no" and yn.probabilities["yes"] == pytest.approx(0.2, abs=1e-3)

    client, _ = fake_client(letter_logprobs=[("D", 0.9), ("C", 0.1)])
    b = OpenAIDecisionBackend(model="m", client=client)
    rt = run(b.decide(_req("q_urg", "rating", rating_min=1, rating_max=5)))
    assert rt.chosen == "4" and set(rt.probabilities) == {"1", "2", "3", "4", "5"}


def test_logprobs_batch_one_call_per_question():
    client, comp = fake_client(letter_logprobs=[("A", 1.0)])
    b = OpenAIDecisionBackend(model="m", client=client)
    reqs = [_req("a"), _req("b", "yes_no"), _req("c", "rating", rating_min=1, rating_max=5)]
    out = run(b.decide_batch(reqs))
    assert [r.question_id for r in out] == ["a", "b", "c"]
    assert len(comp.calls) == 3


def test_logprobs_fallback_to_text_when_no_logprobs():
    client, _ = fake_client(letter_logprobs=None, text="B")
    b = OpenAIDecisionBackend(model="m", client=client)
    res = run(b.decide(_req()))
    assert res.chosen == "keep_watching"
    assert b.diagnostics[-1]["had_logprobs"] is False


def test_shuffle_keeps_probabilities_attached_to_the_right_label():
    # The fake model always puts 0.9 on whichever letter shows "alert_human".
    def lps(prompt):
        letter = re.search(r"^([A-Z])\) alert_human$", prompt, re.M).group(1)
        others = [L for L in "ABCD" if L != letter]
        return [(letter, 0.9)] + [(L, 0.1 / 3) for L in others]

    client, _ = fake_client(letter_logprobs=lps)
    b = OpenAIDecisionBackend(model="m", client=client, shuffle_options=True, seed=3)
    for _ in range(5):
        res = run(b.decide(_req()))
        assert res.chosen == "alert_human"
        assert res.probabilities["alert_human"] == pytest.approx(0.9, abs=1e-3)


# ---------------------------------------------------------------------------
# JSON modes
# ---------------------------------------------------------------------------


def test_verbal_mode_spreads_remaining_mass():
    client, comp = fake_client(json_answer={
        "a": {"answer": "alert_human", "confidence": 0.7},
        "b": {"answer": "yes", "confidence": 0.9},
    })
    b = OpenAIDecisionBackend(model="m", mode="verbal", client=client)
    out = run(b.decide_batch([_req("a"), _req("b", "yes_no")]))
    assert len(comp.calls) == 1
    assert out[0].chosen == "alert_human"
    assert out[0].probabilities["alert_human"] == pytest.approx(0.7)
    assert out[0].probabilities["ignore"] == pytest.approx(0.1)
    assert out[1].probabilities == {"yes": 0.9, "no": pytest.approx(0.1)}
    schema = comp.calls[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["a"]["required"] == ["answer", "confidence"]
    assert schema["properties"]["a"]["properties"]["answer"]["enum"][0] == "ignore"


def test_direct_mode_is_one_hot_and_schema_has_no_confidence():
    client, comp = fake_client(json_answer={"a": {"answer": "ignore"}})
    b = OpenAIDecisionBackend(model="m", mode="direct", client=client)
    out = run(b.decide_batch([_req("a")]))
    assert out[0].probabilities == {"ignore": 1.0, "keep_watching": 0.0, "wake_investigator": 0.0, "alert_human": 0.0}
    schema = comp.calls[0]["response_format"]["json_schema"]["schema"]
    assert "confidence" not in schema["properties"]["a"]["properties"]


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        OpenAIDecisionBackend(model="m", mode="nope", client=object())  # type: ignore[arg-type]


def test_factory_knows_openai_providers(monkeypatch):
    from jev.factory import make_decision_backend

    b = make_decision_backend("openai-verbal")
    assert b.provider_name == "openai-verbal"
