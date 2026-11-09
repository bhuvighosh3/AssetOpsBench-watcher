"""Tests for the mock decision backend."""

import pytest

from jev.mock import MockDecisionBackend
from jev.models import ChoiceOption, DecisionRequest


@pytest.fixture
def backend():
    return MockDecisionBackend()


@pytest.fixture
def backend_with_fixtures():
    return MockDecisionBackend(fixtures={
        "action_q": ("wake_investigator", {"wake_investigator": 0.7, "ignore": 0.3}),
    })


@pytest.mark.anyio
async def test_default_multiple_choice(backend):
    req = DecisionRequest(
        question_id="test_mc",
        question_text="What to do?",
        question_type="multiple_choice",
        options=[ChoiceOption(label="a"), ChoiceOption(label="b")],
    )
    result = await backend.decide(req)
    assert result.question_id == "test_mc"
    assert result.chosen == "keep_watching"
    assert result.latency_ms < 1.0


@pytest.mark.anyio
async def test_default_yes_no(backend):
    req = DecisionRequest(question_id="test_yn", question_text="Yes?", question_type="yes_no")
    result = await backend.decide(req)
    assert result.chosen == "no"


@pytest.mark.anyio
async def test_default_rating(backend):
    req = DecisionRequest(
        question_id="test_r", question_text="Rate?",
        question_type="rating", rating_min=1, rating_max=5,
    )
    result = await backend.decide(req)
    assert result.chosen == "3"


@pytest.mark.anyio
async def test_fixture_override(backend_with_fixtures):
    req = DecisionRequest(
        question_id="action_q", question_text="What?", question_type="multiple_choice",
    )
    result = await backend_with_fixtures.decide(req)
    assert result.chosen == "wake_investigator"
    assert result.probabilities["wake_investigator"] == 0.7


@pytest.mark.anyio
async def test_batch(backend):
    reqs = [
        DecisionRequest(question_id="b1", question_text="Q1", question_type="yes_no"),
        DecisionRequest(question_id="b2", question_text="Q2", question_type="rating", rating_min=1, rating_max=5),
    ]
    results = await backend.decide_batch(reqs)
    assert len(results) == 2
    assert results[0].question_id == "b1"
    assert results[1].question_id == "b2"
