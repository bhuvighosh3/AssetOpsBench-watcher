"""TypeSafe Jev System One backend for typed alarm decisions."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult
from .state_store import DecisionRecord, DecisionStore


URGENCY_LEVELS = [
    "Routine condition; no immediate maintenance needed",
    "Low urgency; monitor and plan maintenance",
    "Moderate urgency; investigate and schedule maintenance",
    "High urgency; prompt action is needed to prevent failure",
    "Critical urgency; immediate action is needed for safety or equipment protection",
]


class JevClient(DecisionBackend):
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_ms: int = 30000,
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
        ctx = request.context
        alarm = ctx.get("alarm", {})

        state = {
            "alarm": {
                "equipment": alarm.get("equipment_id", "unknown"),
                "equipment_class": ctx.get("equipment_class", "unknown"),
                "rule": alarm.get("rule_id", ""),
                "severity": alarm.get("severity", 0),
                "description": alarm.get("description", ""),
                "sensors": alarm.get("sensor_snapshot") or {},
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
                state["past_decisions"] = [
                    record.summary_for_state() for record in past
                ]

        return state

    def _build_question(self, request: DecisionRequest) -> dict[str, Any]:
        question = {"instructions": request.question_text}

        if request.question_type == "multiple_choice":
            if not request.options:
                raise ValueError("Choice question requires options")
            question["type"] = "choice"
            question["criteria"] = {
                option.label: option.description or option.label
                for option in request.options
            }

        elif request.question_type == "rating":
            low = request.rating_min if request.rating_min is not None else 1
            high = request.rating_max if request.rating_max is not None else 5
            if (low, high) != (1, 5):
                raise ValueError("Jev urgency mapping supports ratings 1–5")
            question["type"] = "score"
            question["criteria"] = URGENCY_LEVELS

        elif request.question_type == "yes_no":
            question["type"] = "noul"

        else:
            raise ValueError(f"Unsupported question type: {request.question_type}")

        return question

    def _parse_answer(
        self,
        request: DecisionRequest,
        answer: dict[str, Any],
        latency_ms: float,
    ) -> DecisionResult:
        if request.question_type == "multiple_choice":
            chosen = str(answer["choice"])
            probabilities = {
                str(k): float(v)
                for k, v in answer["probabilities"].items()
            }

        elif request.question_type == "rating":
            # TypeSafe levels 0–4 correspond to urgency ratings 1–5.
            score = float(answer["score"])
            rating = max(1, min(5, int(score + 1 + 0.5)))
            chosen = str(rating)
            probabilities = {
                str(int(k) + 1): float(v)
                for k, v in answer["probabilities"].items()
            }

        else:
            p_yes = float(answer["noul"])
            chosen = "yes" if p_yes >= 0.5 else "no"
            probabilities = {
                "yes": p_yes,
                "no": 1.0 - p_yes,
            }

        return DecisionResult(
            question_id=request.question_id,
            chosen=chosen,
            probabilities=probabilities,
            latency_ms=latency_ms,
        )

    def _store_decision(
        self, request: DecisionRequest, result: DecisionResult
    ) -> None:
        if not self._stateful or not self._store:
            return

        ctx = request.context
        alarm = ctx.get("alarm", {})
        top_prob = max(result.probabilities.values(), default=0.0)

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
        if self._store:
            self._store.record_override(alarm_id, question_id, correction)

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        results = await self.decide_batch([request])
        return results[0]

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        if not requests:
            return []

        question_ids = [request.question_id for request in requests]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("Duplicate question IDs in Jev batch")

        # System One evaluates all questions against one shared state.
        # Group requests by their complete state, including decision memory.
        groups: list[dict[str, Any]] = []
        for request in requests:
            state = self._build_state(request)
            group = next(
                (g for g in groups if g["state"] == state),
                None,
            )
            if group is None:
                group = {"state": state, "requests": []}
                groups.append(group)
            group["requests"].append(request)

        client = await self._get_client()
        by_id: dict[str, DecisionResult] = {}

        for group in groups:
            batch = group["requests"]
            questions = {
                request.question_id: self._build_question(request)
                for request in batch
            }

            if len(questions) != len(batch):
                raise ValueError("Duplicate question IDs in Jev batch")

            payload = {
                "model": os.environ.get("JEV_MODEL", "jev-latest"),
                "state": group["state"],
                "questions": questions,
            }

            started = time.perf_counter()
            response = await client.post("/v1/systemone", json=payload)
            elapsed_ms = (time.perf_counter() - started) * 1000

            response.raise_for_status()
            answers = response.json()["answers"]

            for request in batch:
                answer = answers[request.question_id]
                result = self._parse_answer(request, answer, elapsed_ms)
                by_id[request.question_id] = result
                self._store_decision(request, result)

        return [by_id[request.question_id] for request in requests]

    @property
    def provider_name(self) -> str:
        return "jev-stateful" if self._stateful else "jev"

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
