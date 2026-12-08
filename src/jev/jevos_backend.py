"""jevos decision backend — an open-source, CPU-only typed decision model.

jevos (github.com/feder-cr/jev, MIT) is an open alternative to TypeSafe's Jev:
a local server (``./jev serve``, default ``127.0.0.1:8017``) with the same
System One API as Jev and Strands Decider (``POST /v1/systemone``: a shared
``state`` plus named ``noul`` / ``choice`` / ``score`` questions, answered
with probabilities).  It runs on a laptop CPU in ~30-130 ms, no GPU, no API key.

We reuse ``StrandsDeciderBackend`` for the state text (same prompt as Strands,
Kev and the benchmark) and make the answer parsing tolerant, because jevos'
choice/score answers may arrive in any of these shapes:

* probabilities as ``{label: p}``, as ``[{"label"|"value"|"option": .., "probability": p}]``
  or as a plain list aligned with the criteria order;
* score levels keyed by label (``"3"``, ``"3 moderate"``) or by zero-based index;
* a missing answer (refusal / error) -> uniform distribution, counted.

Env vars:
    ``JEVOS_BASE_URL``  default ``http://127.0.0.1:8017``
    ``JEVOS_MODEL``     default ``jev-latest`` (the model name jevos' README uses)
"""

from __future__ import annotations

import os
import re
import time
from typing import Any

from .models import DecisionRequest, DecisionResult
from .strands_backend import _FC_LABELS, StrandsDeciderBackend

_RATING_NAMES = {1: "routine", 2: "low", 3: "moderate", 4: "high", 5: "critical"}
_LEAD_INT = re.compile(r"^\s*(\d+)")


def _labels(req: DecisionRequest) -> list[str]:
    if req.question_type == "multiple_choice":
        return [o.label for o in req.options or []]
    if req.question_type == "rating":
        return [str(i) for i in range(req.rating_min or 1, (req.rating_max or 5) + 1)]
    return ["yes", "no"]


def _as_pairs(probs: Any, order: list[str]) -> list[tuple[str, float]]:
    """Any probability container -> [(key, p)]; lists without keys follow ``order``."""
    if isinstance(probs, dict):
        return [(str(k), float(v)) for k, v in probs.items() if isinstance(v, (int, float))]
    pairs: list[tuple[str, float]] = []
    if isinstance(probs, list):
        for i, item in enumerate(probs):
            if isinstance(item, dict):
                key = next((item[k] for k in ("label", "value", "option", "name", "level") if k in item), i)
                p = item.get("probability", item.get("p", item.get("prob", 0.0)))
                pairs.append((str(key), float(p)))
            elif isinstance(item, (int, float)) and i < len(order):
                pairs.append((order[i], float(item)))
    return pairs


def normalize_answer(req: DecisionRequest, answer: dict[str, Any] | None,
                     sent_levels: list[str] | None = None) -> tuple[str, dict[str, float], bool]:
    """jevos answer -> (chosen label, probabilities over the request's labels, missing?)."""
    labels = _labels(req)
    if not answer or answer.get("type") in (None, "", "refusal", "error"):
        return labels[0], {lbl: round(1 / len(labels), 6) for lbl in labels}, True

    if req.question_type == "yes_no":
        p = answer.get("noul", answer.get("probability", 0.5))
        p = min(1.0, max(0.0, float(p)))
        return ("yes" if p >= 0.5 else "no"), {"yes": round(p, 6), "no": round(1 - p, 6)}, False

    order = sent_levels if (req.question_type == "rating" and sent_levels) else labels
    pairs = _as_pairs(answer.get("probabilities"), order)
    raw = {lbl: 0.0 for lbl in labels}
    # Score levels keyed by zero-based index ("0".."4"): decide for the whole
    # answer, since "1".."4" alone are ambiguous between index and label.
    zero_based = (req.question_type == "rating" and pairs
                  and all(k.isdigit() and int(k) < len(labels) for k, _ in pairs)
                  and any(k not in raw for k, _ in pairs))
    for key, p in pairs:
        if zero_based:
            raw[labels[int(key)]] += p
        elif key in raw:
            raw[key] += p
        elif req.question_type == "rating":
            if sent_levels and key in sent_levels:              # "3 moderate"
                raw[labels[sent_levels.index(key)]] += p
            elif (m := _LEAD_INT.match(key)) and m.group(1) in raw:
                raw[m.group(1)] += p
    z = sum(raw.values())
    if z <= 0:  # no usable distribution: one-hot on the returned answer
        if req.question_type == "rating":
            s = answer.get("score")
            idx = int(round(float(s))) if isinstance(s, (int, float)) else 0
            chosen = labels[min(max(idx, 0), len(labels) - 1)] if str(idx) not in raw else str(idx)
        else:
            chosen = str(answer.get("choice", labels[0]))
            chosen = chosen if chosen in raw else labels[0]
        return chosen, {lbl: (1.0 if lbl == chosen else 0.0) for lbl in labels}, False
    probs = {k: round(v / z, 6) for k, v in raw.items()}
    return max(probs, key=probs.get), probs, False  # type: ignore[arg-type]


class JevosDecisionBackend(StrandsDeciderBackend):
    """jevos via its local /v1/systemone server; one call per alarm."""

    def __init__(self, base_url: str | None = None, model: str | None = None,
                 timeout_s: float = 60.0) -> None:
        super().__init__(base_url=base_url or os.environ.get("JEVOS_BASE_URL", "http://127.0.0.1:8017"))
        self._timeout = timeout_s
        self._jevos_model = model or os.environ.get("JEVOS_MODEL", "jev-latest")
        self.missing_answers = 0
        self.served_model: str | None = None

    def _build_state(self, request: DecisionRequest) -> str:
        """Benchmark state text when the eval provides it, else the Strands state."""
        return request.context.get("benchmark_state") or super()._build_state(request)

    def _jevos_question(self, req: DecisionRequest) -> tuple[dict[str, Any], list[str] | None]:
        q: dict[str, Any] = {"instructions": req.question_text}
        if req.question_type == "multiple_choice":
            q["type"] = "choice"
            q["criteria"] = {o.label: (_FC_LABELS.get(o.label) or o.description or o.label)
                             for o in req.options or []}
            return q, None
        if req.question_type == "rating":
            levels = [f"{i} {_RATING_NAMES.get(i, '')}".strip()
                      for i in range(req.rating_min or 1, (req.rating_max or 5) + 1)]
            q.update(type="score", criteria=levels)
            return q, levels
        q["type"] = "noul"
        return q, None

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(self, requests: list[DecisionRequest]) -> list[DecisionResult]:
        if not requests:
            return []
        client = await self._get_client()
        questions, levels = {}, {}
        for req in requests:
            questions[req.question_id], levels[req.question_id] = self._jevos_question(req)
        payload = {"model": self._jevos_model, "state": self._build_state(requests[0]), "questions": questions}

        t0 = time.perf_counter()
        resp = await client.post("/v1/systemone", json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        body = resp.json()
        self.served_model = body.get("model", self.served_model)
        answers = body.get("answers", {}) or {}

        results = []
        for req in requests:
            chosen, probs, missing = normalize_answer(req, answers.get(req.question_id), levels[req.question_id])
            self.missing_answers += missing
            results.append(DecisionResult(question_id=req.question_id, chosen=chosen, probabilities=probs,
                                          latency_ms=round(latency_ms / len(requests), 3)))
        return results

    @property
    def provider_name(self) -> str:
        return "jevos"

    @property
    def model_name(self) -> str:
        return self.served_model or self._jevos_model
