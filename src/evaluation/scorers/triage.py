"""Triage scorer for the Watcher agent's 6-question alarm triage output.

Scores each field independently and produces a weighted composite.
"""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from typing import Any

from ..models import Scenario, ScorerResult
from . import register

_WEIGHTS = {
    "action": 0.25,
    "failure_mode": 0.20,
    "failure_code": 0.15,
    "urgency": 0.15,
    "covered_by_wo": 0.15,
    "same_root_cause": 0.10,
}


def _parse_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try to extract JSON from surrounding text.
    for i, c in enumerate(text):
        if c == "{":
            try:
                return json.loads(text[i:])
            except json.JSONDecodeError:
                break
    return None


def _fuzzy_match(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def _score_action(gold: str, pred: str) -> float:
    return 1.0 if gold.strip().lower() == pred.strip().lower() else 0.0


def _score_failure_mode(gold: str, pred: str) -> float:
    if gold.strip().lower() == pred.strip().lower():
        return 1.0
    ratio = _fuzzy_match(gold, pred)
    return ratio if ratio >= 0.6 else 0.0


def _score_failure_code(gold: str, pred: str) -> float:
    return 1.0 if gold.strip().upper() == pred.strip().upper() else 0.0


def _score_urgency(gold: Any, pred: Any) -> float:
    try:
        g, p = int(gold), int(pred)
    except (ValueError, TypeError):
        return 0.0
    delta = abs(g - p)
    if delta == 0:
        return 1.0
    if delta == 1:
        return 0.5
    return 0.0


def _score_bool(gold: Any, pred: Any) -> float:
    def _to_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("true", "yes", "1")
        return bool(v)

    return 1.0 if _to_bool(gold) == _to_bool(pred) else 0.0


def _score_same_root_cause(gold: Any, pred: Any) -> float:
    if isinstance(gold, dict) and isinstance(pred, dict):
        yes_score = _score_bool(gold.get("yes", False), pred.get("yes", False))
        if gold.get("yes") and gold.get("related_alarm") and pred.get("related_alarm"):
            alarm_score = 1.0 if gold["related_alarm"] == pred["related_alarm"] else 0.0
            return 0.7 * yes_score + 0.3 * alarm_score
        return yes_score
    return _score_bool(gold, pred)


def triage_scorer(scenario: Scenario, answer: str, trajectory_text: str) -> ScorerResult:
    """Score a triage answer against ground truth."""
    gold = _parse_json(scenario.expected_answer or "")
    pred = _parse_json(answer)

    if gold is None:
        return ScorerResult(
            scorer="triage", passed=False, score=0.0,
            rationale="Could not parse ground truth as JSON.",
        )
    if pred is None:
        return ScorerResult(
            scorer="triage", passed=False, score=0.0,
            rationale="Could not parse model answer as JSON.",
        )

    field_scores: dict[str, float] = {}
    details: dict[str, Any] = {}

    if "action" in gold:
        s = _score_action(gold["action"], pred.get("action", ""))
        field_scores["action"] = s
        details["action"] = {"gold": gold["action"], "pred": pred.get("action"), "score": s}

    if "failure_mode" in gold:
        s = _score_failure_mode(gold["failure_mode"], pred.get("failure_mode", ""))
        field_scores["failure_mode"] = s
        details["failure_mode"] = {"gold": gold["failure_mode"], "pred": pred.get("failure_mode"), "score": s}

    if "failure_code" in gold:
        s = _score_failure_code(gold["failure_code"], pred.get("failure_code", ""))
        field_scores["failure_code"] = s
        details["failure_code"] = {"gold": gold["failure_code"], "pred": pred.get("failure_code"), "score": s}

    if "urgency" in gold:
        s = _score_urgency(gold["urgency"], pred.get("urgency"))
        field_scores["urgency"] = s
        details["urgency"] = {"gold": gold["urgency"], "pred": pred.get("urgency"), "score": s}

    if "covered_by_wo" in gold:
        s = _score_bool(gold["covered_by_wo"], pred.get("covered_by_wo"))
        field_scores["covered_by_wo"] = s
        details["covered_by_wo"] = {"gold": gold["covered_by_wo"], "pred": pred.get("covered_by_wo"), "score": s}

    if "same_root_cause" in gold:
        s = _score_same_root_cause(gold["same_root_cause"], pred.get("same_root_cause"))
        field_scores["same_root_cause"] = s
        details["same_root_cause"] = {"gold": gold["same_root_cause"], "pred": pred.get("same_root_cause"), "score": s}

    if not field_scores:
        return ScorerResult(
            scorer="triage", passed=False, score=0.0,
            rationale="No scorable fields found in ground truth.",
        )

    weighted_sum = sum(field_scores.get(f, 0.0) * _WEIGHTS.get(f, 0.0) for f in field_scores)
    weight_total = sum(_WEIGHTS.get(f, 0.0) for f in field_scores)
    composite = weighted_sum / weight_total if weight_total > 0 else 0.0

    passed = composite >= 0.5

    return ScorerResult(
        scorer="triage",
        passed=passed,
        score=round(composite, 4),
        rationale=f"Composite triage score {composite:.2%} across {len(field_scores)} fields.",
        details={"field_scores": details, "composite": composite},
    )


def install() -> None:
    register("triage", triage_scorer)
