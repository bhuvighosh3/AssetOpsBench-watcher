"""Tests for the Qwen / open-LLM log-prob decision backend (no torch needed)."""

from __future__ import annotations

import math
import re

import pytest

from jev import make_decision_backend
from jev.models import ChoiceOption, DecisionRequest, DecisionResult
from jev.qwen_backend import (
    CouncilBackend,
    QwenDecisionBackend,
    combine_results,
)

TAIL = "<|assistant|>"


class StubScorer:
    """Pretends to be an LLM.

    ``prefs`` maps an option *label* to a log-score; the stub finds which
    letter that label sits behind in the rendered prompt, so permutation
    handling is exercised for real.  ``letter_bias`` adds a positional bias.
    """

    def __init__(self, prefs=None, letter_bias=None, null_prefs=None):
        self.prefs = prefs or {}
        self.letter_bias = letter_bias or {}
        self.null_prefs = null_prefs
        self.calls = []

    def render(self, system, user):
        return f"<|system|>{system}<|user|>{user}{TAIL}"

    def score(self, prefix, suffixes, candidates):
        self.calls.append((prefix, list(suffixes)))
        prefs = self.prefs
        if self.null_prefs is not None and "N/A" in prefix:
            prefs = self.null_prefs
        out = []
        for suf, cands in zip(suffixes, candidates):
            assert suf.endswith(TAIL)
            slot_label = dict(re.findall(r"^([A-Z])\. (.+?)(?::.*)?$", suf, re.M))
            row = []
            for c in cands:
                label = slot_label.get(c, c).lower().replace(" ", "_")
                row.append(prefs.get(label, 0.0) + self.letter_bias.get(c, 0.0))
            out.append(row)
        return out


def _mc(qid="action", labels=("ignore", "keep_watching", "wake_investigator", "alert_human")):
    return DecisionRequest(
        question_id=qid,
        question_text="What action?",
        question_type="multiple_choice",
        options=[ChoiceOption(label=l) for l in labels],
        context={"benchmark_state": "Severity: 3/5"},
    )


def _yn(qid="covered_by_wo"):
    return DecisionRequest(question_id=qid, question_text="Covered by WO?",
                           question_type="yes_no", context={"benchmark_state": "Severity: 3/5"})


def _rating(qid="urgency"):
    return DecisionRequest(question_id=qid, question_text="Urgency?", question_type="rating",
                           rating_min=1, rating_max=5, context={"benchmark_state": "Severity: 3/5"})


@pytest.mark.anyio
async def test_choice_returns_normalised_distribution():
    stub = StubScorer(prefs={"wake_investigator": 3.0})
    be = QwenDecisionBackend(scorer=stub, n_permutations=1)
    res = await be.decide(_mc())
    assert res.chosen == "wake_investigator"
    assert math.isclose(sum(res.probabilities.values()), 1.0, abs_tol=1e-3)
    assert set(res.probabilities) == {"ignore", "keep_watching", "wake_investigator", "alert_human"}


@pytest.mark.anyio
async def test_permutation_debiasing_cancels_letter_bias():
    # Model has no real preference but loves the letter "A".
    stub = StubScorer(letter_bias={"A": 4.0})
    biased = await QwenDecisionBackend(scorer=stub, n_permutations=1).decide(_mc())
    assert biased.chosen == "ignore"  # always the option behind "A"
    assert biased.probabilities["ignore"] > 0.9

    debiased = await QwenDecisionBackend(scorer=stub, n_permutations=4).decide(_mc())
    vals = list(debiased.probabilities.values())
    assert max(vals) - min(vals) < 1e-3  # uniform: bias fully cancelled


@pytest.mark.anyio
async def test_debiasing_keeps_real_signal():
    stub = StubScorer(prefs={"keep_watching": 2.5}, letter_bias={"A": 2.0})
    res = await QwenDecisionBackend(scorer=stub, n_permutations=4).decide(_mc())
    assert res.chosen == "keep_watching"


@pytest.mark.anyio
async def test_yes_no_and_threshold():
    stub = StubScorer(prefs={"yes": 0.4, "no": 0.0})
    res = await QwenDecisionBackend(scorer=stub).decide(_yn())
    assert res.chosen == "yes"
    assert res.probabilities["yes"] > 0.5
    strict = await QwenDecisionBackend(scorer=stub, yes_threshold=0.9).decide(_yn())
    assert strict.chosen == "no"


@pytest.mark.anyio
async def test_rating_uses_digits_in_natural_order():
    stub = StubScorer(prefs={"4": 2.0})
    res = await QwenDecisionBackend(scorer=stub).decide(_rating())
    assert res.chosen == "4"
    assert list(res.probabilities) == ["1", "2", "3", "4", "5"]


@pytest.mark.anyio
async def test_batch_shares_one_prefix_and_one_scoring_call():
    stub = StubScorer(prefs={"alert_human": 1.0, "yes": 1.0, "5": 1.0})
    be = QwenDecisionBackend(scorer=stub, n_permutations=4)
    res = await be.decide_batch([_mc(), _yn(), _rating()])
    assert [r.chosen for r in res] == ["alert_human", "yes", "5"]
    assert len(stub.calls) == 1  # single batched pass over the cached prefix
    prefix, suffixes = stub.calls[0]
    assert "Severity: 3/5" in prefix
    assert all("Severity" not in s for s in suffixes)
    assert len(suffixes) == 4 + 2 + 1  # mc perms + yes/no both orders + rating


@pytest.mark.anyio
async def test_contextual_calibration_removes_prior():
    # The model always prefers "ignore", even with no information at all.
    stub = StubScorer(prefs={"ignore": 2.0, "wake_investigator": 1.5},
                      null_prefs={"ignore": 2.0})
    plain = await QwenDecisionBackend(scorer=stub).decide(_mc())
    assert plain.chosen == "ignore"
    n_before = len(stub.calls)
    calib = await QwenDecisionBackend(scorer=stub, calibrate=True).decide(_mc())
    assert calib.chosen == "wake_investigator"
    assert len(stub.calls) - n_before == 2  # real state + content-free state


@pytest.mark.anyio
async def test_council_averages_members():
    a = QwenDecisionBackend(scorer=StubScorer(prefs={"ignore": 1.0}), n_permutations=1)
    b = QwenDecisionBackend(scorer=StubScorer(prefs={"alert_human": 2.0}), n_permutations=1)
    c = QwenDecisionBackend(scorer=StubScorer(prefs={"alert_human": 2.0}), n_permutations=1)
    res = await CouncilBackend([a, b, c]).decide(_mc())
    assert res.chosen == "alert_human"
    assert math.isclose(sum(res.probabilities.values()), 1.0, abs_tol=1e-3)


def test_combine_results_weights():
    req = [_yn()]
    r1 = [DecisionResult(question_id="covered_by_wo", chosen="yes", probabilities={"yes": 0.9, "no": 0.1})]
    r2 = [DecisionResult(question_id="covered_by_wo", chosen="no", probabilities={"yes": 0.2, "no": 0.8})]
    out = combine_results(req, [r1, r2], [1.0, 3.0])
    assert out[0].chosen == "no"
    assert math.isclose(out[0].probabilities["yes"], 0.375, abs_tol=1e-4)


def test_factory_registers_qwen_providers(monkeypatch):
    be = make_decision_backend("qwen")
    assert isinstance(be, QwenDecisionBackend)
    assert be.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    hf = make_decision_backend("hf:HuggingFaceTB/SmolLM2-1.7B-Instruct")
    assert hf.model_name == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert make_decision_backend("qwen-fewshot").provider_name.endswith("-fewshot")
    council = make_decision_backend("qwen-council")
    assert isinstance(council, CouncilBackend) and len(council.members) == 3


class RerankStub:
    """Scores each (query, document) pair by the label inside <Document>."""

    def __init__(self, prefs):
        self.prefs = prefs
        self.calls = 0

    def render(self, system, user):  # pragma: no cover - unused
        return user

    def score(self, prefix, suffixes, candidates):
        self.calls += 1
        out = []
        for s in suffixes:
            doc = re.search(r"<Document>: ([^:<]+)", s).group(1).strip().lower().replace(" ", "_")
            out.append([self.prefs.get(doc, 0.0), 0.0])
        return out


@pytest.mark.anyio
async def test_reranker_scores_each_option_independently():
    from jev.qwen_backend import RerankerDecisionBackend

    stub = RerankStub({"alert_human": 2.0, "yes": 1.0, "4": 1.5})
    be = RerankerDecisionBackend(scorer=stub)
    res = await be.decide_batch([_mc(), _yn(), _rating()])
    assert [r.chosen for r in res] == ["alert_human", "yes", "4"]
    assert stub.calls == 1
    assert be.provider_name == "reranker[Qwen3-Reranker-0.6B]"


def test_null_state_keeps_rules_and_examples():
    from jev.qwen_backend import NULL_STATE, null_state

    st = "CURRENT ALARM\nSeverity: 4/5\n\nALARM TRIAGE DECISION FRAMEWORK\nrules...\n\nPAST TRIAGE DECISIONS ON X\nex"
    ns = null_state(st)
    assert ns.startswith(NULL_STATE)
    assert "Severity: 4/5" not in ns
    assert "rules..." in ns and "PAST TRIAGE DECISIONS" in ns
    assert null_state("just an alarm") == NULL_STATE


@pytest.mark.anyio
async def test_mixed_alarm_batch_rejected():
    other = _yn()
    other = other.model_copy(update={"context": {"benchmark_state": "different"}})
    with pytest.raises(ValueError):
        await QwenDecisionBackend(scorer=StubScorer()).decide_batch([_mc(), other])


class CountingBackend(QwenDecisionBackend):
    """Wraps a stub scorer and counts batches (to check lazy big-model use)."""

    def __init__(self, prefs):
        super().__init__(scorer=StubScorer(prefs=prefs), n_permutations=4)
        self.batches = 0

    async def decide_batch(self, requests):
        self.batches += 1
        return await super().decide_batch(requests)


@pytest.mark.anyio
async def test_cascade_keeps_confident_small_answer():
    from jev.qwen_backend import CascadeBackend

    small = CountingBackend({"keep_watching": 5.0})
    big = CountingBackend({"alert_human": 5.0})
    cas = CascadeBackend(small, big, tau=0.6)
    res = await cas.decide_batch([_mc(), _yn()])
    assert res[0].chosen == "keep_watching"
    assert big.batches == 0 and cas.last_deferred is False


@pytest.mark.anyio
async def test_cascade_defers_unsure_alarm_to_big_model():
    from jev.qwen_backend import CascadeBackend

    small = CountingBackend({})  # uniform -> action confidence 0.25
    big = CountingBackend({"alert_human": 5.0, "yes": 3.0})
    cas = CascadeBackend(small, big, tau=0.6)
    res = await cas.decide_batch([_mc(), _yn()])
    assert [r.chosen for r in res] == ["alert_human", "yes"]
    assert big.batches == 1 and cas.last_deferred is True
    assert "cascade[" in cas.provider_name


def test_factory_registers_qwen_cascade(monkeypatch):
    from jev.qwen_backend import CascadeBackend

    monkeypatch.setenv("QWEN_CASCADE_TAU", "0.5")
    cas = make_decision_backend("qwen-cascade")
    assert isinstance(cas, CascadeBackend)
    assert cas.tau == 0.5
    assert cas.small.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cas.big.model_name == "Qwen/Qwen2.5-3B-Instruct"
