"""Tests for the zero-shot NLI decision backend (no torch / model download)."""

from __future__ import annotations

import math

import pytest

from jev.models import ChoiceOption, DecisionRequest, DecisionResult
from jev.nli_backend import (
    NLIDecisionBackend,
    _entailment_index,
    question_to_statement,
)

STATE = "Severity: 3/5\nWORK ORDERS:\n- WO-1 open"


class StubScorer:
    """Pretends to be an NLI model.

    ``prefs`` maps a substring of the hypothesis to an entailment logit; the
    not-entailment logit is always 0.  Records every call.
    """

    def __init__(self, prefs=None, default=0.0):
        self.prefs = prefs or {}
        self.default = default
        self.calls = []

    def __call__(self, premise, hypotheses):
        self.calls.append((premise, list(hypotheses)))
        out = []
        for h in hypotheses:
            ent = self.default
            for key, val in self.prefs.items():
                if key in h:
                    ent = val
            out.append((ent, 0.0))
        return out


def _mc(qid="action", labels=("ignore", "keep_watching", "wake_investigator", "alert_human"),
        state=STATE, descs=None):
    descs = descs or {}
    return DecisionRequest(
        question_id=qid,
        question_text="What action?",
        question_type="multiple_choice",
        options=[ChoiceOption(label=l, description=descs.get(l)) for l in labels],
        context={"benchmark_state": state},
    )


def _yn(qid="covered_by_wo", text="Covered by WO?", state=STATE):
    return DecisionRequest(question_id=qid, question_text=text,
                           question_type="yes_no", context={"benchmark_state": state})


def _rating(qid="urgency", options=None):
    return DecisionRequest(
        question_id=qid, question_text="Urgency?", question_type="rating",
        options=[ChoiceOption(label=o) for o in options] if options else None,
        rating_min=None if options else 1, rating_max=None if options else 5,
        context={"benchmark_state": STATE},
    )


@pytest.mark.anyio
async def test_action_softmax_over_entailment_logits():
    stub = StubScorer(prefs={"wake investigator": 2.0})
    be = NLIDecisionBackend(scorer=stub)
    res = await be.decide(_mc())
    assert isinstance(res, DecisionResult)
    assert res.chosen == "wake_investigator"
    assert set(res.probabilities) == {"ignore", "keep_watching", "wake_investigator", "alert_human"}
    assert math.isclose(sum(res.probabilities.values()), 1.0, abs_tol=1e-3)
    expected = math.exp(2) / (math.exp(2) + 3)
    assert res.probabilities["wake_investigator"] == pytest.approx(expected, abs=1e-3)
    premise, hyps = stub.calls[0]
    assert premise == STATE
    assert hyps[1] == "The correct triage action for this alarm is to keep watching."


@pytest.mark.anyio
async def test_yes_no_uses_entail_vs_not_entail():
    stub = StubScorer(prefs={"work order": 1.0})
    be = NLIDecisionBackend(scorer=stub)
    res = await be.decide(_yn())
    p = 1 / (1 + math.exp(-1.0))
    assert res.chosen == "yes"
    assert res.probabilities["yes"] == pytest.approx(p, abs=1e-3)
    assert res.probabilities["no"] == pytest.approx(1 - p, abs=1e-3)
    assert stub.calls[0][1] == ["This alarm is already covered by an open work order."]


@pytest.mark.anyio
async def test_yes_threshold_and_no_answer():
    stub = StubScorer(default=-2.0)
    res = await NLIDecisionBackend(scorer=stub).decide(_yn("same_root_cause"))
    assert res.chosen == "no"
    assert "shares a root cause" in stub.calls[0][1][0]
    # A low threshold flips it.
    res = await NLIDecisionBackend(scorer=stub, yes_threshold=0.1).decide(_yn("same_root_cause"))
    assert res.chosen == "yes"


@pytest.mark.anyio
async def test_rating_hypotheses_and_labels():
    stub = StubScorer(prefs={" 4 out of 5": 3.0})
    be = NLIDecisionBackend(scorer=stub)
    res = await be.decide(_rating(options=["1 routine", "2 low", "3 moderate", "4 high", "5 critical"]))
    assert res.chosen == "4 high"
    assert list(res.probabilities) == ["1 routine", "2 low", "3 moderate", "4 high", "5 critical"]
    assert stub.calls[0][1][4] == "The urgency of this alarm is 5 out of 5 (critical)."
    # Numeric range without options.
    res = await be.decide(_rating())
    assert res.chosen == "4"
    assert stub.calls[1][1][0] == "The urgency of this alarm is 1 out of 5."


@pytest.mark.anyio
async def test_failure_code_and_mode_hypotheses():
    stub = StubScorer(prefs={"overheating": 2.0})
    be = NLIDecisionBackend(scorer=stub)
    res = await be.decide(_mc("failure_code", labels=("FC001", "FC006")))
    assert res.chosen == "FC006"
    assert stub.calls[0][1] == [
        "The fault is FC001: equipment won't start.",
        "The fault is FC006: overheating or temperature exceedance.",
    ]
    stub = StubScorer(prefs={"refrigerant leak": 1.0})
    res = await NLIDecisionBackend(scorer=stub).decide(
        _mc("failure_mode", labels=("tube scaling", "refrigerant leak")))
    assert res.chosen == "refrigerant leak"
    assert stub.calls[0][1][0] == "The most likely failure mode is tube scaling."


@pytest.mark.anyio
async def test_batch_single_scorer_call_per_premise():
    stub = StubScorer(prefs={"alert human": 1.0, "work order": 2.0})
    be = NLIDecisionBackend(scorer=stub)
    reqs = [_mc(), _yn(), _rating(), _mc(state="other state")]
    res = await be.decide_batch(reqs)
    assert [r.question_id for r in res] == ["action", "covered_by_wo", "urgency", "action"]
    assert len(stub.calls) == 2  # one per distinct premise
    assert len(stub.calls[0][1]) == 4 + 1 + 5
    assert {c[0] for c in stub.calls} == {STATE, "other state"}
    assert res[0].chosen == res[3].chosen == "alert_human"
    assert all(r.latency_ms >= 0 for r in res)
    assert await be.decide_batch([]) == []


@pytest.mark.anyio
async def test_margin_mode():
    class S:
        def __call__(self, premise, hyps):
            # option 0: high entail but also high not-entail; option 1: clear margin
            return [(3.0, 3.0), (2.0, -2.0)][: len(hyps)]

    req = _mc(labels=("ignore", "alert_human"))
    assert (await NLIDecisionBackend(scorer=S()).decide(req)).chosen == "ignore"
    assert (await NLIDecisionBackend(scorer=S(), score_mode="margin").decide(req)).chosen == "alert_human"


@pytest.mark.anyio
async def test_state_falls_back_to_builder():
    stub = StubScorer()
    be = NLIDecisionBackend(scorer=stub)
    be._state_builder = lambda req: f"built:{req.context['alarm_id']}"
    req = DecisionRequest(question_id="action", question_text="?", question_type="multiple_choice",
                          options=[ChoiceOption(label="ignore")], context={"alarm_id": "A1"})
    await be.decide(req)
    assert stub.calls[0][0] == "built:A1"


def test_question_to_statement():
    assert question_to_statement("Is this alarm already covered by an existing open work order?") == (
        "This alarm is already covered by an existing open work order.")
    assert question_to_statement(
        "Does this alarm share a root cause with another currently active alarm?") == (
        "This alarm shares a root cause with another currently active alarm.")
    assert question_to_statement("Is there a leak?") == "There is a leak."
    assert question_to_statement("Should we page?").startswith('The answer to the question "Should we page?"')


@pytest.mark.anyio
async def test_generic_yes_no_fallback_and_override():
    stub = StubScorer()
    be = NLIDecisionBackend(scorer=stub)
    await be.decide(_yn("needs_parts", "Does the pump need replacement parts?"))
    assert stub.calls[-1][1] == ["The pump needs replacement parts."]
    req = DecisionRequest(question_id="x", question_text="?", question_type="yes_no",
                          context={"benchmark_state": STATE, "nli_hypothesis": "Custom."})
    await be.decide(req)
    assert stub.calls[-1][1] == ["Custom."]


def test_entailment_index_and_metadata():
    assert _entailment_index({0: "entailment", 1: "not_entailment"}) == 0
    assert _entailment_index({0: "contradiction", 1: "neutral", 2: "ENTAILMENT"}) == 2
    with pytest.raises(ValueError):
        _entailment_index({0: "LABEL_0", 1: "LABEL_1"})
    be = NLIDecisionBackend(scorer=StubScorer(), n_permutations=4, calibrate=False)
    assert be.provider_name == "nli[ModernBERT-large-zeroshot-v2.0]"
    assert NLIDecisionBackend(model="org/foo", scorer=StubScorer()).provider_name == "nli[foo]"
    with pytest.raises(ValueError):
        NLIDecisionBackend(score_mode="bogus")
