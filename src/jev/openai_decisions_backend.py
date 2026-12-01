"""OpenAI Decisions API backend — OpenAI's typed decision model (``gpt-6-luna``).

The Decisions API (``POST /v1/decisions``, public beta since Oct 2026) is
OpenAI's answer to TypeSafe's Jev: one shared ``input`` plus a list of typed
questions, each answered with probabilities instead of text.  That matches
the Watcher exactly: one alarm, six questions.

Question mapping:

=================  ===================  ==========================================
Watcher type       Decisions type       Probabilities we report
=================  ===================  ==========================================
multiple_choice    ``choice``           ``answer.probabilities`` per choice value
rating (1-5)       ``score`` (5 levels) ``answer.probabilities`` per level label;
                                        chosen = most likely level (not the
                                        rounded score, which can land on a level
                                        the model gave ~0%)
yes_no             ``predicate``        yes = ``answer.probability``, no = 1 - yes
=================  ===================  ==========================================

A ``refusal`` answer gets a uniform distribution and is counted in
``diagnostics`` so it shows up in the results.

Two input styles:

``jev`` (default)
    The structured alarm state Jev receives (same fields as
    ``JevClient._build_state``), as JSON.  Use this for the Jev vs OpenAI
    Decisions head-to-head.
``rules``
    The Strands state text with the decision rules (what Strands, Kev and the
    chat-model OpenAI baseline see).

We call the HTTP endpoint directly (like ``JevClient``) because the repo's
pinned ``openai`` SDK (2.x) predates ``client.decisions`` (added in 3.26).

Env vars:
    ``OPENAI_API_KEY``           required
    ``OPENAI_DECISIONS_MODEL``   default ``gpt-6-luna`` (the only supported model)
    ``OPENAI_BASE_URL``          default ``https://api.openai.com/v1``
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from typing import Any, Literal

import httpx

from .models import DecisionRequest, DecisionResult
from .strands_backend import _FC_LABELS, StrandsDeciderBackend

InputStyle = Literal["jev", "rules"]

_RATING_NAMES = {1: "routine", 2: "low", 3: "moderate", 4: "high", 5: "critical"}
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def jev_state(context: dict[str, Any]) -> dict[str, Any]:
    """Same state object ``JevClient._build_state`` sends to Jev (non-stateful)."""
    alarm = context.get("alarm", {}) or {}
    return {
        "alarm": {
            "equipment": alarm.get("equipment_id", "unknown"),
            "equipment_class": context.get("equipment_class", "unknown"),
            "rule": alarm.get("rule_id", ""),
            "severity": alarm.get("severity", 0),
            "description": alarm.get("description", ""),
            "sensors": alarm.get("sensor_snapshot", {}),
            "alarm_count_7d": alarm.get("alarm_count_7d", 0),
            "repair_rate": alarm.get("previous_repair_rate", 0.0),
        },
        "work_orders": context.get("open_work_orders", []),
        "other_alarms": context.get("other_active_alarms", []),
    }


def build_question(request: DecisionRequest) -> dict[str, Any]:
    """Watcher DecisionRequest -> Decisions API question object."""
    q: dict[str, Any] = {"name": request.question_id, "instructions": request.question_text}
    if request.question_type == "multiple_choice":
        if not request.options or len(request.options) < 2:
            raise ValueError(f"{request.question_id}: choice questions need >= 2 options")
        choices = []
        for o in request.options:
            desc = _FC_LABELS.get(o.label) or o.description
            item: dict[str, Any] = {"value": o.label}
            if desc and desc != o.label:
                item["description"] = desc
            choices.append(item)
        q.update(type="choice", choices=choices)
    elif request.question_type == "rating":
        lo, hi = request.rating_min or 1, request.rating_max or 5
        if not 2 <= hi - lo + 1 <= 10:
            raise ValueError("score questions need 2-10 levels")
        q.update(type="score", levels=[
            {"label": str(i), "description": _RATING_NAMES.get(i, str(i))} for i in range(lo, hi + 1)
        ])
    elif request.question_type == "yes_no":
        q["type"] = "predicate"
    else:
        raise ValueError(f"unsupported question type {request.question_type!r}")
    return q


def _labels(request: DecisionRequest) -> list[str]:
    if request.question_type == "multiple_choice":
        return [o.label for o in request.options or []]
    if request.question_type == "rating":
        return [str(i) for i in range(request.rating_min or 1, (request.rating_max or 5) + 1)]
    return ["yes", "no"]


def parse_answer(request: DecisionRequest, answer: dict[str, Any]) -> tuple[str, dict[str, float], bool]:
    """Decisions API answer -> (chosen, probabilities, refused)."""
    labels = _labels(request)
    kind = answer.get("type")
    if kind == "refusal" or kind is None:
        return labels[0], {lbl: round(1 / len(labels), 6) for lbl in labels}, True

    if kind == "predicate":
        p = float(answer.get("probability", 0.0))
        p = min(1.0, max(0.0, p))
        probs = {"yes": round(p, 6), "no": round(1 - p, 6)}
        return ("yes" if p >= 0.5 else "no"), probs, False

    raw: dict[str, float] = {lbl: 0.0 for lbl in labels}
    if kind == "choice":
        for item in answer.get("probabilities", []) or []:
            key = str(item.get("value"))
            if key in raw:
                raw[key] += float(item.get("probability", 0.0))
        fallback = str(answer.get("choice"))
    elif kind == "score":
        for item in answer.get("probabilities", []) or []:
            key = str(item.get("label"))
            if key not in raw and isinstance(item.get("value"), int) and item["value"] < len(labels):
                key = labels[item["value"]]  # level index -> label
            if key in raw:
                raw[key] += float(item.get("probability", 0.0))
        idx = int(round(float(answer.get("score", 0.0))))
        fallback = labels[min(max(idx, 0), len(labels) - 1)]
    else:
        raise ValueError(f"unknown answer type {kind!r}")

    z = sum(raw.values())
    if z <= 0:  # no distribution returned: one-hot on the returned answer
        raw = {lbl: (1.0 if lbl == fallback else 0.0) for lbl in labels}
        z = 1.0
    probs = {k: round(v / z, 6) for k, v in raw.items()}
    chosen = max(probs, key=probs.get)  # type: ignore[arg-type]
    return chosen, probs, False


class OpenAIDecisionsBackend(StrandsDeciderBackend):
    """OpenAI Decisions API as a Watcher decision backend (one call per alarm)."""

    def __init__(
        self,
        model: str | None = None,
        input_style: InputStyle = "jev",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 5,
        max_concurrency: int = 8,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__()  # gives us _build_state (rules style)
        if input_style not in ("jev", "rules"):
            raise ValueError(f"unknown input_style {input_style!r}")
        self._model_name = model or os.environ.get("OPENAI_DECISIONS_MODEL", "gpt-6-luna")
        self._input_style: InputStyle = input_style
        self._api_key = api_key
        self._base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._sem = asyncio.Semaphore(max_concurrency)
        self._http = http_client
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.diagnostics: list[dict[str, Any]] = []

    def reset_usage(self) -> None:
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.diagnostics = []

    async def _http_client(self) -> httpx.AsyncClient:
        if self._http is None:
            key = self._api_key or os.environ["OPENAI_API_KEY"]
            self._http = httpx.AsyncClient(
                base_url=self._base,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                timeout=self._timeout_s,
            )
        return self._http

    def build_input(self, request: DecisionRequest) -> str:
        if self._input_style == "rules":
            return request.context.get("benchmark_state") or self._build_state(request)
        return "Alarm state:\n" + json.dumps(jev_state(request.context), indent=1, default=str)

    def build_payload(self, requests: list[DecisionRequest]) -> dict[str, Any]:
        return {
            "model": self._model_name,
            "input": self.build_input(requests[0]),
            "questions": [build_question(r) for r in requests],
        }

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        client = await self._http_client()
        delay = 1.0
        for attempt in range(self._max_retries + 1):
            try:
                resp = await client.post("/decisions", json=payload)
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == self._max_retries:
                    raise
            else:
                if resp.status_code not in _RETRY_STATUS or attempt == self._max_retries:
                    if resp.status_code >= 400:
                        raise RuntimeError(
                            f"OpenAI Decisions API error {resp.status_code}: {resp.text[:500]}"
                        )
                    return resp.json()
            await asyncio.sleep(delay + random.random() * 0.5)
            delay = min(delay * 2, 20.0)
        raise RuntimeError("unreachable")

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(self, requests: list[DecisionRequest]) -> list[DecisionResult]:
        """All questions for one alarm in a single Decisions call (shared input)."""
        if not requests:
            return []
        payload = self.build_payload(requests)
        t0 = time.perf_counter()
        async with self._sem:
            body = await self._post(payload)
        latency_ms = (time.perf_counter() - t0) * 1000

        self.usage["calls"] += 1
        u = body.get("usage") or {}
        self.usage["prompt_tokens"] += int(u.get("input_tokens", 0) or 0)
        self.usage["completion_tokens"] += int(u.get("output_tokens", 0) or 0)

        answers = body.get("answers", [])
        by_name = {a.get("name"): a for a in answers if a.get("name")}
        per_q = latency_ms / len(requests)
        results, refused = [], []
        for i, req in enumerate(requests):
            ans = by_name.get(req.question_id) or (answers[i] if i < len(answers) else {"type": "refusal"})
            chosen, probs, was_refused = parse_answer(req, ans)
            if was_refused:
                refused.append(req.question_id)
            results.append(DecisionResult(
                question_id=req.question_id, chosen=chosen, probabilities=probs,
                latency_ms=round(per_q, 2),
            ))
        self.diagnostics.append({
            "latency_ms": round(latency_ms, 1),
            "refusals": refused,
            "confidence": {a.get("name"): a.get("confidence") for a in answers if "confidence" in a},
            "score": {a.get("name"): a.get("score") for a in answers if a.get("type") == "score"},
        })
        return results

    @property
    def provider_name(self) -> str:
        return "openai-decisions" if self._input_style == "jev" else "openai-decisions-rules"

    @property
    def model_name(self) -> str:
        return self._model_name

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
