"""Tests for the TypeSafe Jev System One client."""

from __future__ import annotations

import json

import httpx
import pytest

from jev.client import JevClient
from jev.models import ChoiceOption, DecisionRequest


def _make_backend(responses):
    backend = JevClient(
        api_key="test-key",
        base_url="http://test:8000",
    )

    def handler(request):
        assert request.url.path == "/v1/systemone"
        assert request.headers["Authorization"] == "Bearer test-key"

        body = json.loads(request.content)
        assert body["model"] == "jev-latest"
        assert "state" in body

        return httpx.Response(
            200,
            json={
                "model": "jev-latest",
                "answers": {
                    qid: responses[qid]
                    for qid in body["questions"]
                },
            },
        )

    backend._client = httpx.AsyncClient(
        base_url="http://test:8000",
        headers={"Authorization": "Bearer test-key"},
        transport=httpx.MockTransport(handler),
    )
    return backend


def _choice_request(qid, labels):
    return DecisionRequest(
        question_id=qid,
        question_text=f"Choose {qid}",
        question_type="multiple_choice",
        options=[
            ChoiceOption(label=label, description=label)
            for label in labels
        ],
    )


@pytest.mark.anyio
async def test_choice_question():
    backend = _make_backend({
        "action": {
            "type": "choice",
            "choice": "wake_investigator",
            "probabilities": {
                "ignore": 0.1,
                "wake_investigator": 0.9,
            },
        },
    })

    try:
        result = await backend.decide(
            _choice_request("action", ["ignore", "wake_investigator"])
        )
        assert result.chosen == "wake_investigator"
        assert result.probabilities["wake_investigator"] == pytest.approx(0.9)
        assert result.latency_ms >= 0
    finally:
        await backend.close()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "probability, expected",
    [(0.1, "no"), (0.3, "no"), (0.5, "yes"), (0.82, "yes")],
)
async def test_noul_question(probability, expected):
    backend = _make_backend({
        "covered": {
            "type": "noul",
            "noul": probability,
        },
    })

    request = DecisionRequest(
        question_id="covered",
        question_text="Covered by work order?",
        question_type="yes_no",
    )

    try:
        result = await backend.decide(request)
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
            "probabilities": {
                "0": 0.1,
                "1": 0.2,
                "2": 0.5,
                "3": 0.15,
                "4": 0.05,
            },
        },
    })

    request = DecisionRequest(
        question_id="urgency",
        question_text="How urgent?",
        question_type="rating",
        rating_min=1,
        rating_max=5,
    )

    try:
        result = await backend.decide(request)
        assert result.chosen == "3"
        assert result.probabilities["3"] == pytest.approx(0.5)
        assert set(result.probabilities) == {"1", "2", "3", "4", "5"}
    finally:
        await backend.close()


@pytest.mark.anyio
async def test_batch_six_questions():
    responses = {
        "action": {
            "type": "choice",
            "choice": "keep_watching",
            "probabilities": {
                "ignore": 0.2,
                "keep_watching": 0.8,
            },
        },
        "failure_mode": {
            "type": "choice",
            "choice": "bearing_failure",
            "probabilities": {
                "bearing_failure": 0.9,
                "seal_leakage": 0.1,
            },
        },
        "failure_code": {
            "type": "choice",
            "choice": "FC003",
            "probabilities": {
                "FC001": 0.1,
                "FC003": 0.9,
            },
        },
        "urgency": {
            "type": "score",
            "score": 2.0,
            "probabilities": {
                "0": 0.0,
                "1": 0.1,
                "2": 0.8,
                "3": 0.1,
                "4": 0.0,
            },
        },
        "covered": {
            "type": "noul",
            "noul": 0.8,
        },
        "root_cause": {
            "type": "noul",
            "noul": 0.2,
        },
    }

    backend = _make_backend(responses)

    requests = [
        _choice_request(
            "action", ["ignore", "keep_watching"]
        ),
        _choice_request(
            "failure_mode", ["bearing_failure", "seal_leakage"]
        ),
        _choice_request(
            "failure_code", ["FC001", "FC003"]
        ),
        DecisionRequest(
            question_id="urgency",
            question_text="How urgent?",
            question_type="rating",
            rating_min=1,
            rating_max=5,
        ),
        DecisionRequest(
            question_id="covered",
            question_text="Covered?",
            question_type="yes_no",
        ),
        DecisionRequest(
            question_id="root_cause",
            question_text="Same root cause?",
            question_type="yes_no",
        ),
    ]

    try:
        results = await backend.decide_batch(requests)
        assert len(results) == 6
        assert [result.chosen for result in results] == [
            "keep_watching",
            "bearing_failure",
            "FC003",
            "3",
            "yes",
            "no",
        ]
    finally:
        await backend.close()


@pytest.mark.anyio
async def test_duplicate_question_ids():
    backend = _make_backend({})

    requests = [
        DecisionRequest(
            question_id="duplicate",
            question_text="First question",
            question_type="yes_no",
        ),
        DecisionRequest(
            question_id="duplicate",
            question_text="Second question",
            question_type="yes_no",
        ),
    ]

    try:
        with pytest.raises(ValueError, match="Duplicate question IDs"):
            await backend.decide_batch(requests)
    finally:
        await backend.close()
