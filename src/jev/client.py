"""Jev (TypeSafe System One) typed decision client.

Uses the System One ``state`` field to pass structured alarm context and
past decisions, so all questions evaluate the same state independently.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult
from .state_store import DecisionRecord, DecisionStore


class JevClient(DecisionBackend):
    """Calls TypeSafe's System One API for typed decisions.

    When ``stateful=True``, past decisions are stored and injected into the
    ``state`` field as ``past_decisions``, so the model learns from experience.
    Overrides from the Investigator are recorded via :meth:`record_override`.

    Env vars: ``JEV_API_KEY``, ``JEV_BASE_URL``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_ms: int = 5000,
        stateful: bool = False,
        store_path: str = "data/jev_decisions.jsonl",
        max_past_decisions: int = 3,
    ) -> None:
        self._api_key = api_key or os.environ["JEV_API_KEY"]
        self._base_url = (
            base_url or os.environ.get("JEV_BASE_URL", "https://api.typesafe.ai")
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
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self._timeout,
            )
        return self._client

    def _build_state(self, request: DecisionRequest) -> dict[str, Any]:
        """Build the System One state object from the request context."""
        ctx = request.context
        alarm = ctx.get("alarm", {})

        state: dict[str, Any] = {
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
                state["past_decisions"] = [r.summary_for_state() for r in past]

        return state

    def _build_question(self, request: DecisionRequest) -> dict[str, Any]:
        q: dict[str, Any] = {
            "question": request.question_text,
            "question_type": request.question_type,
        }
        if request.options:
            q["options"] = [
                {"label": o.label, "description": o.description}
                for o in request.options
            ]
        if request.rating_min is not None:
            q["rating_min"] = request.rating_min
        if request.rating_max is not None:
            q["rating_max"] = request.rating_max
        return q

    def _build_payload(self, request: DecisionRequest) -> dict[str, Any]:
        return {
            "state": self._build_state(request),
            **self._build_question(request),
        }

    def _store_decision(
        self, request: DecisionRequest, result: DecisionResult
    ) -> None:
        if not self._stateful or not self._store:
            return
        ctx = request.context
        alarm = ctx.get("alarm", {})
        top_prob = max(result.probabilities.values()) if result.probabilities else 0.0
        self._store.store(DecisionRecord(
            alarm_id=alarm.get("alert_id", request.question_id),
            question_id=request.question_id,
            question_type=request.question_type,
            equipment_class=ctx.get("equipment_class", ""),
            rule_id=alarm.get("rule_id", ""),
            severity=alarm.get("severity", 0),
            chosen=result.chosen,
            confidence=top_prob,
        ))

    def record_override(
        self, alarm_id: str, question_id: str, correction: str
    ) -> None:
        """Record that the Investigator overrode a Watcher decision."""
        if self._store:
            self._store.record_override(alarm_id, question_id, correction)

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        client = await self._get_client()
        payload = self._build_payload(request)

        t0 = time.perf_counter()
        resp = await client.post("/v1/decide", json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000

        resp.raise_for_status()
        body = resp.json()

        result = DecisionResult(
            question_id=request.question_id,
            chosen=body.get("chosen", ""),
            probabilities=body.get("probabilities", {}),
            latency_ms=latency_ms,
        )
        self._store_decision(request, result)
        return result

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        client = await self._get_client()

        # System One: one state per request, all questions see it
        # For batch, we send per-request since state differs per alarm
        payloads = [self._build_payload(r) for r in requests]

        t0 = time.perf_counter()
        resp = await client.post("/v1/decide/batch", json={"questions": payloads})
        total_latency_ms = (time.perf_counter() - t0) * 1000

        resp.raise_for_status()
        body = resp.json()
        answers = body.get("answers", [])

        per_q_latency = total_latency_ms / max(len(requests), 1)
        results = []
        for req, ans in zip(requests, answers):
            result = DecisionResult(
                question_id=req.question_id,
                chosen=ans.get("chosen", ""),
                probabilities=ans.get("probabilities", {}),
                latency_ms=per_q_latency,
            )
            self._store_decision(req, result)
            results.append(result)
        return results

    @property
    def provider_name(self) -> str:
        if self._stateful:
            return "jev-stateful"
        return "jev"

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
