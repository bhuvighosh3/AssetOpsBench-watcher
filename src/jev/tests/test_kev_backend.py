"""Tests for the Kev decision backend."""

from __future__ import annotations

import json

import httpx
import pytest

from jev import make_decision_backend
from jev.kev_backend import KevDecisionBackend
from jev.models import ChoiceOption, DecisionRequest


def _make_backend(responses):
    backend = KevDecisionBackend(base_url="http://test:8009")

    def handler(request):
        assert request.url.path == "/v1/systemone"
        body = json.loads(request.content)
        assert body["model"] == "kev-latest"
        assert "state" in body

        return httpx.Response(
            200,
            json={
                "model": "kev-latest",
                "answers": {
                    qid: responses[qid]
                    for qid in body["questions"]
                },
            },
        )

    backend._client = httpx.AsyncClient(
        base_url="http://test:8009",
        transport=httpx.MockTransport(handler),
    )
    return backend


@pytest.mark.anyio
async def test_choice_question():
    backend = _make_backend({
        "action": {
            "type": "choice",
            "choice": "wake_investigator",
            "confidence": 0.1994,
            "probabilities": {
                "ignore": 0.1365,
                "keep_watching": 0.2975,
                "wake_investigator": 0.3995,
                "alert_human": 0.1665,
            },
        },
    })

    req = DecisionRequest(
        question_id="action",
        question_text="What action should be taken?",
        question_type="multiple_choice",
        options=[
            ChoiceOption(label="ignore", description="Ignore"),
            ChoiceOption(label="keep_watching", description="Monitor"),
            ChoiceOption(label="wake_investigator", description="Investigate"),
            ChoiceOption(label="alert_human", description="Alert human"),
        ],
    )

    try:
        result = await backend.decide(req)
        assert result.chosen == "wake_investigator"
        assert result.probabilities["wake_investigator"] == pytest.approx(0.3995)
        assert result.latency_ms > 0
    finally:
        await backend.close()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "probability, expected",
    [(0.1068, "no"), (0.3, "no"), (0.5, "yes"), (0.82, "yes")],
)
async def test_noul_question(probability, expected):
    backend = _make_backend({
        "covered": {"type": "noul", "noul": probability},
    })

    req = DecisionRequest(
        question_id="covered",
        question_text="Covered by work order?",
        question_type="yes_no",
    )

    try:
        result = await backend.decide(req)
        assert result.chosen == expected
        assert result.probabilities["yes"] == pytest.approx(probability)
        assert result.probabilities["no"] == pytest.approx(1 - probability)
    finally:
        await backend.close()


@pytest.mark.anyio
async def test_score_rating():
    backend = _make_backend({
        "urgency": {
            "type": "score",
            "score": 1.9875,
            "legend": {
                "0": "1", "1": "2", "2": "3", "3": "4", "4": "5",
            },
            "probabilities": {
                "0": 0.1615,
                "1": 0.1809,
                "2": 0.3159,
                "3": 0.1920,
                "4": 0.1497,
            },
        },
    })

    req = DecisionRequest(
        question_id="urgency",
        question_text="How urgent?",
        question_type="rating",
        rating_min=1,
        rating_max=5,
    )

    try:
        result = await backend.decide(req)
        assert result.chosen == "3"
        assert result.probabilities["3"] == pytest.approx(0.3159)
        assert set(result.probabilities) == {"1", "2", "3", "4", "5"}
    finally:
        await backend.close()


@pytest.mark.anyio
async def test_batch_six_questions():
    responses = {
        "action": {
            "type": "choice",
            "choice": "keep_watching",
            "probabilities": {"ignore": 0.2, "keep_watching": 0.8},
        },
        "failure_mode": {
            "type": "choice",
            "choice": "condenser_fouling",
            "probabilities": {"condenser_fouling": 0.7, "bearing_wear": 0.3},
        },
        "failure_code": {
            "type": "choice",
            "choice": "FC003",
            "probabilities": {"FC001": 0.1, "FC003": 0.9},
        },
        "urgency": {
            "type": "score",
            "score": 1.0,
            "legend": {"0": "1", "1": "2", "2": "3", "3": "4", "4": "5"},
            "probabilities": {
                "0": 0.1, "1": 0.8, "2": 0.1, "3": 0.0, "4": 0.0,
            },
        },
        "covered": {"type": "noul", "noul": 0.15},
        "root_cause": {"type": "noul", "noul": 0.72},
    }

    backend = _make_backend(responses)

    requests = [
        DecisionRequest(
            question_id=qid,
            question_text=qid,
            question_type="multiple_choice",
            options=[
                ChoiceOption(label=label, description=label)
                for label in responses[qid]["probabilities"]
            ],
        )
        for qid in ["action", "failure_mode", "failure_code"]
    ]

    requests.append(DecisionRequest(
        question_id="urgency",
        question_text="Urgency?",
        question_type="rating",
        rating_min=1,
        rating_max=5,
    ))

    for qid in ["covered", "root_cause"]:
        requests.append(DecisionRequest(
            question_id=qid,
            question_text=qid,
            question_type="yes_no",
        ))

    try:
        results = await backend.decide_batch(requests)
        assert len(results) == 6
        assert [r.chosen for r in results] == [
            "keep_watching",
            "condenser_fouling",
            "FC003",
            "2",
            "no",
            "yes",
        ]
        assert all(r.latency_ms > 0 for r in results)
    finally:
        await backend.close()


@pytest.mark.anyio
async def test_empty_batch():
    backend = KevDecisionBackend()
    assert await backend.decide_batch([]) == []


def test_factory_registration():
    backend = make_decision_backend("kev")
    assert isinstance(backend, KevDecisionBackend)
    assert backend.provider_name == "kev"


def test_env_var_fallback(monkeypatch):
    monkeypatch.setenv("KEV_BASE_URL", "http://custom:9000")
    monkeypatch.setenv("KEV_MODEL", "custom-kev")

    backend = KevDecisionBackend()
    assert backend._base_url == "http://custom:9000"
    assert backend._model == "custom-kev"


@pytest.mark.anyio
async def test_http_error():
    backend = KevDecisionBackend(base_url="http://test:8009")
    backend._client = httpx.AsyncClient(
        base_url="http://test:8009",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(500)
        ),
    )

    req = DecisionRequest(
        question_id="q1",
        question_text="What?",
        question_type="yes_no",
    )

    try:
        with pytest.raises(httpx.HTTPStatusError):
            await backend.decide(req)
    finally:
        await backend.close()
