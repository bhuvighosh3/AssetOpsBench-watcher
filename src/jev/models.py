"""Pydantic models for the typed decision protocol."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChoiceOption(BaseModel):
    """One answer option for a multiple-choice question."""

    label: str
    description: str | None = None


class DecisionRequest(BaseModel):
    """A single typed question sent to a decision backend."""

    question_id: str
    question_text: str
    question_type: Literal["multiple_choice", "rating", "yes_no"]
    options: list[ChoiceOption] | None = None
    rating_min: int | None = None
    rating_max: int | None = None
    context: dict[str, Any] = Field(default_factory=dict)


class DecisionResult(BaseModel):
    """Response from a decision backend for one question."""

    question_id: str
    chosen: str
    probabilities: dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0


class TriageBatch(BaseModel):
    """Groups the 6 triage questions for one alarm."""

    alarm_id: str
    requests: list[DecisionRequest]


class TriageVerdict(BaseModel):
    """Groups the 6 decision results for one alarm."""

    alarm_id: str
    results: list[DecisionResult]
