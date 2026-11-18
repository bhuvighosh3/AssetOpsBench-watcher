"""Strands Decider typed decision backend.

An open-source, self-hosted alternative to TypeSafe Jev.  Strands Decider
is a small decision model that picks between options, rates on a scale, and
answers yes/no — with calibrated probabilities, in milliseconds.

The user runs ``strands-decider serve <model> --port 8000`` and this backend
calls it over HTTP at ``/v1/systemone``.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult
from .state_store import DecisionRecord, DecisionStore

_NOUL_THRESHOLD = 0.5


class StrandsDeciderBackend(DecisionBackend):
    """Calls a self-hosted Strands Decider server for typed decisions.

    Question type mapping::

        multiple_choice  →  choice
        yes_no           →  noul
        rating           →  score

    When ``stateful=True``, past decisions are persisted and injected into
    the ``state`` field, mirroring :class:`jev.client.JevClient`'s behavior.

    Env var: ``STRANDS_BASE_URL`` (default ``http://localhost:8000``).
    """

    def __init__(
        self,
        base_url: str | None = None,
        timeout_ms: int = 5000,
        stateful: bool = False,
        store_path: str = "data/strands_decisions.jsonl",
        max_past_decisions: int = 3,
    ) -> None:
        self._base_url = (
            base_url
            or os.environ.get("STRANDS_BASE_URL", "http://localhost:8000")
        ).rstrip("/")
        self._timeout = timeout_ms / 1000.0
        self._client: httpx.AsyncClient | None = None
        self._stateful = stateful
        self._store = DecisionStore(store_path) if stateful else None
        self._max_past = max_past_decisions

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={"Content-Type": "application/json"},
                timeout=self._timeout,
            )
        return self._client

    # -- State & question building -----------------------------------------

    def _build_state(self, request: DecisionRequest) -> str:
        """Build a text state from the request context.

        Strands Decider takes ``state`` as a string (or structured JSON
        serialized to string), not a nested object like Jev.
        """
        ctx = request.context
        alarm = ctx.get("alarm", {})

        state_obj: dict[str, Any] = {
            "alarm": {
                "equipment": alarm.get("equipment_id", "unknown"),
                "equipment_class": ctx.get("equipment_class", "unknown"),
                "rule": alarm.get("rule_id", ""),
                "severity": alarm.get("severity", 0),
                "description": alarm.get("description", ""),
                "sensors": alarm.get("sensor_snapshot", {}),
                "alarm_count_7d": alarm.get("alarm_count_7d", 0),
                "repair_rate": alarm.get("previous_repair_rate", 0.0),
            },
            "work_orders": ctx.get("open_work_orders", []),
            "other_alarms": ctx.get("other_active_alarms", []),
        }

        if self._stateful and self._store:
            past = self._store.retrieve(
                question_type=request.question_type,
                equipment_class=ctx.get("equipment_class", ""),
                rule_id=alarm.get("rule_id", ""),
                max_results=self._max_past,
            )
            if past:
                state_obj["past_decisions"] = [
                    r.summary_for_state() for r in past
                ]

        return json.dumps(state_obj, separators=(",", ":"))

    def _build_question(
        self, request: DecisionRequest
    ) -> dict[str, Any]:
        """Map a DecisionRequest to a Strands question dict.

        Strands v0.3+ uses ``criteria`` — a dict for choice (option→description),
        an array of strings for score, and optional for noul.
        """
        if request.question_type == "multiple_choice":
            criteria = {
                o.label: o.description for o in request.options
            } if request.options else {}
            return {
                "type": "choice",
                "instructions": request.question_text,
                "criteria": criteria,
            }
        if request.question_type == "yes_no":
            return {
                "type": "noul",
                "instructions": request.question_text,
            }
        if request.question_type == "rating":
            lo = request.rating_min or 1
            hi = request.rating_max or 5
            criteria = [str(i) for i in range(lo, hi + 1)]
            return {
                "type": "score",
                "instructions": request.question_text,
                "criteria": criteria,
            }
        raise ValueError(f"unsupported question type: {request.question_type}")

    # -- Response parsing --------------------------------------------------

    @staticmethod
    def _parse_choice(answer: dict[str, Any]) -> tuple[str, dict[str, float]]:
        chosen = answer.get("choice", "")
        probs = answer.get("probabilities", {})
        return chosen, probs

    @staticmethod
    def _parse_noul(answer: dict[str, Any]) -> tuple[str, dict[str, float]]:
        noul_val = answer.get("noul", 0.5)
        chosen = "yes" if noul_val >= _NOUL_THRESHOLD else "no"
        probs = {"yes": round(noul_val, 4), "no": round(1 - noul_val, 4)}
        return chosen, probs

    @staticmethod
    def _parse_score(
        answer: dict[str, Any], request: DecisionRequest
    ) -> tuple[str, dict[str, float]]:
        score_val = answer.get("score", 0.0)
        probs = answer.get("probabilities", {})

        lo = request.rating_min or 1
        hi = request.rating_max or 5
        chosen = str(max(lo, min(hi, round(score_val))))

        if not probs and "probabilities" not in answer:
            probs = {str(i): 0.0 for i in range(lo, hi + 1)}
            if chosen in probs:
                probs[chosen] = 1.0
        return chosen, probs

    def _parse_answer(
        self, answer: dict[str, Any], request: DecisionRequest
    ) -> tuple[str, dict[str, float]]:
        atype = answer.get("type", "")
        if atype == "choice":
            return self._parse_choice(answer)
        if atype == "noul":
            return self._parse_noul(answer)
        if atype == "score":
            return self._parse_score(answer, request)
        raise ValueError(f"unexpected answer type from Strands: {atype}")

    # -- Decision storage (stateful mode) ----------------------------------

    def _store_decision(
        self, request: DecisionRequest, result: DecisionResult
    ) -> None:
        if not self._stateful or not self._store:
            return
        ctx = request.context
        alarm = ctx.get("alarm", {})
        top_prob = (
            max(result.probabilities.values()) if result.probabilities else 0.0
        )
        self._store.store(
            DecisionRecord(
                alarm_id=alarm.get("alert_id", request.question_id),
                question_id=request.question_id,
                question_type=request.question_type,
                equipment_class=ctx.get("equipment_class", ""),
                rule_id=alarm.get("rule_id", ""),
                severity=alarm.get("severity", 0),
                chosen=result.chosen,
                confidence=top_prob,
            )
        )

    def record_override(
        self, alarm_id: str, question_id: str, correction: str
    ) -> None:
        """Record that the Investigator overrode a Watcher decision."""
        if self._store:
            self._store.record_override(alarm_id, question_id, correction)

    # -- DecisionBackend interface -----------------------------------------

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        results = await self.decide_batch([request])
        return results[0]

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        """Send all questions in one /v1/systemone call."""
        client = await self._get_client()

        state = self._build_state(requests[0]) if requests else ""
        questions: dict[str, Any] = {}
        for req in requests:
            questions[req.question_id] = self._build_question(req)

        payload = {"state": state, "questions": questions}

        t0 = time.perf_counter()
        resp = await client.post("/v1/systemone", json=payload)
        total_latency_ms = (time.perf_counter() - t0) * 1000

        resp.raise_for_status()
        body = resp.json()
        answers = body.get("answers", {})

        per_q_latency = total_latency_ms / max(len(requests), 1)
        results = []
        for req in requests:
            answer = answers.get(req.question_id, {})
            chosen, probs = self._parse_answer(answer, req)
            result = DecisionResult(
                question_id=req.question_id,
                chosen=chosen,
                probabilities=probs,
                latency_ms=per_q_latency,
            )
            self._store_decision(req, result)
            results.append(result)
        return results

    @property
    def provider_name(self) -> str:
        if self._stateful:
            return "strands-stateful"
        return "strands"

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
