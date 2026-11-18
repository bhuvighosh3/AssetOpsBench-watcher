"""Tests for the Strands Decider decision backend."""

from __future__ import annotations

import json

import httpx
import pytest

from jev.models import ChoiceOption, DecisionRequest
from jev.strands_backend import StrandsDeciderBackend


def _mock_transport(responses: dict[str, dict]) -> httpx.MockTransport:
    """Return a transport that replies with canned JSON for each path."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        # Build answers keyed by question_id from the request
        questions = body.get("questions", {})
        answers: dict = {}
        for qid, q in questions.items():
            if qid in responses:
                answers[qid] = responses[qid]
            elif q["type"] == "choice":
                labels = list(q.get("criteria", {}).keys())
                answers[qid] = {
                    "type": "choice",
                    "choice": labels[0] if labels else "",
                    "probabilities": {lb: 1.0 / len(labels) for lb in labels},
                    "confidence": 1.0 / len(labels) if labels else 0.0,
                }
            elif q["type"] == "noul":
                answers[qid] = {"type": "noul", "noul": 0.5}
            elif q["type"] == "score":
                criteria = q.get("criteria", [])
                answers[qid] = {
                    "type": "score",
                    "score": 1.0,
                    "legend": {str(i): c for i, c in enumerate(criteria)},
                    "probabilities": {str(i): 1.0 / len(criteria) for i in range(len(criteria))},
                    "confidence": 1.0 / len(criteria) if criteria else 0.0,
                }
        return httpx.Response(
            200,
            json={"model": "test-model", "answers": answers},
        )

    return httpx.MockTransport(handler)


def _make_backend(responses: dict[str, dict] | None = None) -> StrandsDeciderBackend:
    backend = StrandsDeciderBackend(base_url="http://test:8000")
    transport = _mock_transport(responses or {})
    backend._client = httpx.AsyncClient(
        base_url="http://test:8000", transport=transport
    )
    return backend


# -- Choice (multiple_choice) ---------------------------------------------


@pytest.mark.anyio
async def test_choice_question():
    backend = _make_backend({
        "q1": {
            "type": "choice",
            "choice": "wake_investigator",
            "confidence": 0.6,
            "probabilities": {
                "ignore": 0.1,
                "keep_watching": 0.2,
                "wake_investigator": 0.6,
                "alert_human": 0.1,
            },
        },
    })
    req = DecisionRequest(
        question_id="q1",
        question_text="What action should be taken?",
        question_type="multiple_choice",
        options=[
            ChoiceOption(label="ignore"),
            ChoiceOption(label="keep_watching"),
            ChoiceOption(label="wake_investigator"),
            ChoiceOption(label="alert_human"),
        ],
    )
    result = await backend.decide(req)
    assert result.question_id == "q1"
    assert result.chosen == "wake_investigator"
    assert result.probabilities["wake_investigator"] == 0.6
    assert result.latency_ms > 0
    await backend.close()


# -- Noul (yes_no) --------------------------------------------------------


@pytest.mark.anyio
async def test_noul_yes():
    backend = _make_backend({
        "q5": {"type": "noul", "noul": 0.82},
    })
    req = DecisionRequest(
        question_id="q5",
        question_text="Covered by work order?",
        question_type="yes_no",
    )
    result = await backend.decide(req)
    assert result.chosen == "yes"
    assert result.probabilities["yes"] == pytest.approx(0.82)
    assert result.probabilities["no"] == pytest.approx(0.18)
    await backend.close()


@pytest.mark.anyio
async def test_noul_no():
    backend = _make_backend({
        "q5": {"type": "noul", "noul": 0.3},
    })
    req = DecisionRequest(
        question_id="q5",
        question_text="Covered by work order?",
        question_type="yes_no",
    )
    result = await backend.decide(req)
    assert result.chosen == "no"
    assert result.probabilities["yes"] == pytest.approx(0.3)
    await backend.close()


@pytest.mark.anyio
async def test_noul_boundary():
    backend = _make_backend({
        "q5": {"type": "noul", "noul": 0.5},
    })
    req = DecisionRequest(
        question_id="q5",
        question_text="Covered?",
        question_type="yes_no",
    )
    result = await backend.decide(req)
    assert result.chosen == "yes"
    await backend.close()


# -- Score (rating) -------------------------------------------------------


@pytest.mark.anyio
async def test_score_rating():
    backend = _make_backend({
        "q4": {
            "type": "score",
            "score": 2.7,
            "probabilities": {"1": 0.05, "2": 0.15, "3": 0.5, "4": 0.2, "5": 0.1},
        },
    })
    req = DecisionRequest(
        question_id="q4",
        question_text="How urgent?",
        question_type="rating",
        rating_min=1,
        rating_max=5,
    )
    result = await backend.decide(req)
    # score 2.7 → round(2.7) = 3, clamped to 1–5
    assert result.chosen == "3"
    assert result.probabilities["3"] == 0.5
    await backend.close()


@pytest.mark.anyio
async def test_score_clamp_low():
    backend = _make_backend({
        "q4": {"type": "score", "score": -1.0, "probabilities": {}},
    })
    req = DecisionRequest(
        question_id="q4",
        question_text="How urgent?",
        question_type="rating",
        rating_min=1,
        rating_max=5,
    )
    result = await backend.decide(req)
    assert result.chosen == "1"
    await backend.close()


# -- Batch (all 6 questions in one call) ----------------------------------


@pytest.mark.anyio
async def test_batch_six_questions():
    responses = {
        "a_action": {
            "type": "choice",
            "choice": "ignore",
            "confidence": 0.8,
            "probabilities": {"ignore": 0.8, "keep_watching": 0.1, "wake_investigator": 0.05, "alert_human": 0.05},
        },
        "a_failure_mode": {
            "type": "choice",
            "choice": "condenser_fouling",
            "confidence": 0.7,
            "probabilities": {"condenser_fouling": 0.7, "bearing_wear": 0.3},
        },
        "a_failure_code": {
            "type": "choice",
            "choice": "FC003",
            "confidence": 0.9,
            "probabilities": {"FC001": 0.1, "FC003": 0.9},
        },
        "a_urgency": {
            "type": "score",
            "score": 1.0,
            "probabilities": {"1": 0.1, "2": 0.6, "3": 0.2, "4": 0.05, "5": 0.05},
        },
        "a_covered_by_wo": {"type": "noul", "noul": 0.15},
        "a_same_root_cause": {"type": "noul", "noul": 0.72},
    }
    backend = _make_backend(responses)

    reqs = [
        DecisionRequest(
            question_id="a_action",
            question_text="What action?",
            question_type="multiple_choice",
            options=[
                ChoiceOption(label="ignore"),
                ChoiceOption(label="keep_watching"),
                ChoiceOption(label="wake_investigator"),
                ChoiceOption(label="alert_human"),
            ],
        ),
        DecisionRequest(
            question_id="a_failure_mode",
            question_text="Failure mode?",
            question_type="multiple_choice",
            options=[
                ChoiceOption(label="condenser_fouling"),
                ChoiceOption(label="bearing_wear"),
            ],
        ),
        DecisionRequest(
            question_id="a_failure_code",
            question_text="Failure code?",
            question_type="multiple_choice",
            options=[ChoiceOption(label="FC001"), ChoiceOption(label="FC003")],
        ),
        DecisionRequest(
            question_id="a_urgency",
            question_text="Urgency?",
            question_type="rating",
            rating_min=1,
            rating_max=5,
        ),
        DecisionRequest(
            question_id="a_covered_by_wo",
            question_text="Covered by WO?",
            question_type="yes_no",
        ),
        DecisionRequest(
            question_id="a_same_root_cause",
            question_text="Same root cause?",
            question_type="yes_no",
        ),
    ]
    results = await backend.decide_batch(reqs)

    assert len(results) == 6
    assert results[0].chosen == "ignore"
    assert results[1].chosen == "condenser_fouling"
    assert results[2].chosen == "FC003"
    assert results[3].chosen == "1"  # score 1.0 → round(1.0) = 1
    assert results[4].chosen == "no"
    assert results[5].chosen == "yes"
    await backend.close()


# -- Provider name ---------------------------------------------------------


def test_provider_name():
    backend = StrandsDeciderBackend(base_url="http://test:8000")
    assert backend.provider_name == "strands"


def test_provider_name_stateful():
    backend = StrandsDeciderBackend(
        base_url="http://test:8000", stateful=True
    )
    assert backend.provider_name == "strands-stateful"


# -- Env var fallback ------------------------------------------------------


def test_env_var_fallback(monkeypatch):
    monkeypatch.setenv("STRANDS_BASE_URL", "http://custom:9000")
    backend = StrandsDeciderBackend()
    assert backend._base_url == "http://custom:9000"


def test_default_url():
    backend = StrandsDeciderBackend()
    assert backend._base_url == "http://localhost:8000"


# -- HTTP error handling ---------------------------------------------------


@pytest.mark.anyio
async def test_http_error():
    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "internal"})

    backend = StrandsDeciderBackend(base_url="http://test:8000")
    backend._client = httpx.AsyncClient(
        base_url="http://test:8000",
        transport=httpx.MockTransport(error_handler),
    )
    req = DecisionRequest(
        question_id="q1",
        question_text="What?",
        question_type="yes_no",
    )
    with pytest.raises(httpx.HTTPStatusError):
        await backend.decide(req)
    await backend.close()
