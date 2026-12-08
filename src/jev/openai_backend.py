"""OpenAI decision backend — the "large LLM deciding directly" baseline.

Implements :class:`DecisionBackend` on top of the OpenAI Chat Completions API
so an OpenAI model can be dropped into the Watcher and scored on exactly the
same questions as Jev, Laya, Strands and Kev.

Three modes, matching the proposal's comparison table (Section 3):

``logprobs`` (default)
    One call per question.  Options are listed as letters (A, B, C, ...) and
    the model must answer with a single letter.  We read ``top_logprobs`` on
    that one token and renormalise over the valid letters, so every option
    gets a real probability.  This is the fairest comparison with typed
    decision models.  Requires a non-reasoning model (e.g. ``gpt-4.1-mini``,
    ``gpt-4o-mini``); reasoning models do not return logprobs.

``verbal``
    One call per alarm answering all questions as strict JSON, each with a
    stated confidence in [0, 1].  The chosen option gets that confidence and
    the rest is spread evenly over the other options.  ("LLM with a stated
    confidence".)

``direct``
    Same single JSON call, but no confidence: the chosen option gets
    probability 1.  ("LLM deciding directly, no confidence".)

The alarm state text is the same one :class:`StrandsDeciderBackend` builds
(equipment profile, sensors, history, work orders, decision rules), so the
OpenAI model sees what Strands and Kev see.

Env vars:
    ``OPENAI_API_KEY``   required
    ``OPENAI_MODEL``     default ``gpt-4.1-mini``
    ``OPENAI_BASE_URL``  optional, for OpenAI-compatible gateways
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import string
import time
from typing import Any, Literal

from .models import DecisionRequest, DecisionResult
from .strands_backend import _FC_LABELS, StrandsDeciderBackend

Mode = Literal["logprobs", "verbal", "direct"]

_LETTERS = string.ascii_uppercase

_SYSTEM_LOGPROBS = (
    "You are an automated triage decision model for industrial equipment "
    "alarms. You will be given the current alarm state and ONE question with "
    "lettered options. Reply with exactly one capital letter: the option you "
    "choose. Do not write anything else."
)

_SYSTEM_JSON = (
    "You are an automated triage decision model for industrial equipment "
    "alarms. You will be given the current alarm state and several questions. "
    "Answer every question by choosing one of its allowed answers."
)

_SYSTEM_JSON_CONF = _SYSTEM_JSON + (
    " For each answer also give your confidence: the probability, from 0 to 1, "
    "that your chosen answer is correct."
)


def _option_labels(request: DecisionRequest) -> list[str]:
    """Answer labels for a request, in a fixed order."""
    if request.question_type == "multiple_choice":
        if not request.options:
            raise ValueError(f"{request.question_id}: multiple_choice needs options")
        return [o.label for o in request.options]
    if request.question_type == "rating":
        lo = request.rating_min or 1
        hi = request.rating_max or 5
        return [str(i) for i in range(lo, hi + 1)]
    if request.question_type == "yes_no":
        return ["yes", "no"]
    raise ValueError(f"unsupported question type: {request.question_type}")


def _option_descriptions(request: DecisionRequest) -> dict[str, str]:
    """Human-readable text shown next to each option."""
    labels = _option_labels(request)
    if request.question_type == "multiple_choice":
        out = {}
        for o in request.options or []:
            desc = _FC_LABELS.get(o.label) or o.description
            out[o.label] = desc if desc and desc != o.label else o.label
        return out
    if request.question_type == "rating":
        names = {1: "routine", 2: "low", 3: "moderate", 4: "high", 5: "critical"}
        return {lbl: f"{lbl} ({names.get(int(lbl), '')})".replace(" ()", "") for lbl in labels}
    return {lbl: lbl for lbl in labels}


def _normalise_token(tok: str) -> str:
    return tok.strip().strip(").:.*\"'").upper()


def letter_probabilities(
    top_logprobs: list[tuple[str, float]], n_options: int
) -> tuple[dict[str, float], float]:
    """Turn one token's top-logprobs into a distribution over option letters.

    Returns ``(probs_by_letter, valid_mass)`` where ``valid_mass`` is the total
    raw probability the model put on valid letters (a sanity diagnostic: low
    values mean the model wanted to say something other than a letter).
    """
    valid = set(_LETTERS[:n_options])
    mass: dict[str, float] = {}
    for tok, lp in top_logprobs:
        letter = _normalise_token(tok)
        if letter in valid:
            mass[letter] = mass.get(letter, 0.0) + math.exp(lp)
    total = sum(mass.values())
    if total <= 0:
        return {}, 0.0
    # Letters that fell outside the top-k get a tiny floor so log-loss stays finite.
    floor = 1e-6
    probs = {L: mass.get(L, 0.0) + floor for L in _LETTERS[:n_options]}
    z = sum(probs.values())
    return {L: p / z for L, p in probs.items()}, total


class OpenAIDecisionBackend(StrandsDeciderBackend):
    """OpenAI LLM as a decision backend.  See module docstring for modes."""

    def __init__(
        self,
        model: str | None = None,
        mode: Mode = "logprobs",
        temperature: float = 0.0,
        max_concurrency: int = 8,
        shuffle_options: bool = False,
        seed: int = 0,
        client: Any | None = None,
        base_url: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        # Parent gives us _build_state (same prompt as Strands/Kev).  Its HTTP
        # client is never created because we never call its decide_batch.
        super().__init__()
        if mode not in ("logprobs", "verbal", "direct"):
            raise ValueError(f"unknown mode {mode!r}")
        self._model_name = model or os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
        self._mode: Mode = mode
        self._temperature = temperature
        self._sem = asyncio.Semaphore(max_concurrency)
        self._shuffle = shuffle_options
        self._rng = random.Random(seed)
        self._oa_client = client
        self._oa_base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._timeout_s = timeout_s
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.diagnostics: list[dict[str, Any]] = []

    # -- client ------------------------------------------------------------

    def _client_or_create(self) -> Any:
        if self._oa_client is None:
            from openai import AsyncOpenAI  # lazy: only needed for real calls

            kwargs: dict[str, Any] = {"max_retries": 5, "timeout": self._timeout_s}
            if self._oa_base_url:
                kwargs["base_url"] = self._oa_base_url
            self._oa_client = AsyncOpenAI(**kwargs)
        return self._oa_client

    def _record_usage(self, resp: Any) -> None:
        self.usage["calls"] += 1
        u = getattr(resp, "usage", None)
        if u is not None:
            self.usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
            self.usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0

    def reset_usage(self) -> None:
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.diagnostics = []

    # -- state ---------------------------------------------------------------

    def _state_for(self, request: DecisionRequest) -> str:
        """Alarm state text.  Evaluation harnesses may pass it pre-built."""
        pre = request.context.get("benchmark_state")
        if pre:
            return pre
        return self._build_state(request)

    # -- logprobs mode -------------------------------------------------------

    def _logprob_prompt(
        self, state: str, request: DecisionRequest, order: list[str]
    ) -> str:
        descs = _option_descriptions(request)
        lines = [f"{_LETTERS[i]}) {descs[lbl]}" for i, lbl in enumerate(order)]
        last = _LETTERS[len(order) - 1]
        return (
            f"{state}\n\n"
            f"QUESTION: {request.question_text}\n\n"
            f"OPTIONS:\n" + "\n".join(lines) + "\n\n"
            f"Answer with a single letter (A-{last})."
        )

    async def _decide_logprobs(self, state: str, request: DecisionRequest) -> DecisionResult:
        labels = _option_labels(request)
        if len(labels) > 20:
            raise ValueError("logprobs mode supports at most 20 options (top_logprobs limit)")
        order = list(labels)
        if self._shuffle:
            self._rng.shuffle(order)

        prompt = self._logprob_prompt(state, request, order)
        client = self._client_or_create()

        t0 = time.perf_counter()
        async with self._sem:
            resp = await client.chat.completions.create(
                model=self._model_name,
                messages=[
                    {"role": "system", "content": _SYSTEM_LOGPROBS},
                    {"role": "user", "content": prompt},
                ],
                temperature=self._temperature,
                max_tokens=1,
                logprobs=True,
                top_logprobs=20,
            )
        latency_ms = (time.perf_counter() - t0) * 1000
        self._record_usage(resp)

        choice = resp.choices[0]
        content = choice.message.content or ""
        top: list[tuple[str, float]] = []
        lp = getattr(choice, "logprobs", None)
        if lp is not None and getattr(lp, "content", None):
            top = [(t.token, t.logprob) for t in lp.content[0].top_logprobs]

        by_letter, valid_mass = letter_probabilities(top, len(order))
        if not by_letter:
            # No usable logprobs (e.g. a reasoning model): fall back to the text answer.
            letter = _normalise_token(content)[:1]
            by_letter = {L: (1.0 if L == letter else 0.0) for L in _LETTERS[: len(order)]}
            valid_mass = 0.0

        probs = {order[i]: round(by_letter[_LETTERS[i]], 6) for i in range(len(order))}
        probs = {lbl: probs[lbl] for lbl in labels}  # back to canonical order
        chosen = max(probs, key=probs.get)  # type: ignore[arg-type]

        self.diagnostics.append({
            "question_id": request.question_id,
            "raw_text": content,
            "valid_letter_mass": round(valid_mass, 4),
            "had_logprobs": bool(top),
        })
        return DecisionResult(
            question_id=request.question_id,
            chosen=chosen,
            probabilities=probs,
            latency_ms=round(latency_ms, 2),
        )

    # -- JSON modes (verbal / direct) ----------------------------------------

    def _json_schema(self, requests: list[DecisionRequest]) -> dict[str, Any]:
        with_conf = self._mode == "verbal"
        props: dict[str, Any] = {}
        for req in requests:
            item: dict[str, Any] = {
                "type": "object",
                "properties": {"answer": {"type": "string", "enum": _option_labels(req)}},
                "required": ["answer"],
                "additionalProperties": False,
            }
            if with_conf:
                item["properties"]["confidence"] = {"type": "number"}
                item["required"].append("confidence")
            props[req.question_id] = item
        return {
            "name": "triage_answers",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": props,
                "required": list(props),
                "additionalProperties": False,
            },
        }

    def _json_prompt(self, state: str, requests: list[DecisionRequest]) -> str:
        blocks = []
        for req in requests:
            descs = _option_descriptions(req)
            opts = "\n".join(f'  - "{lbl}": {d}' for lbl, d in descs.items())
            blocks.append(f"[{req.question_id}] {req.question_text}\n  Allowed answers:\n{opts}")
        return f"{state}\n\nQUESTIONS:\n\n" + "\n\n".join(blocks)

    async def _decide_json(self, state: str, requests: list[DecisionRequest]) -> list[DecisionResult]:
        client = self._client_or_create()
        system = _SYSTEM_JSON_CONF if self._mode == "verbal" else _SYSTEM_JSON
        t0 = time.perf_counter()
        async with self._sem:
            resp = await client.chat.completions.create(
                model=self._model_name,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": self._json_prompt(state, requests)},
                ],
                temperature=self._temperature,
                response_format={"type": "json_schema", "json_schema": self._json_schema(requests)},
            )
        latency_ms = (time.perf_counter() - t0) * 1000
        self._record_usage(resp)

        raw = resp.choices[0].message.content or "{}"
        data = json.loads(raw)
        per_q = latency_ms / max(len(requests), 1)
        results = []
        for req in requests:
            labels = _option_labels(req)
            ans = data.get(req.question_id, {})
            chosen = ans.get("answer", labels[0])
            if chosen not in labels:
                chosen = labels[0]
            if self._mode == "verbal":
                conf = float(ans.get("confidence", 1.0))
                conf = min(1.0, max(0.0, conf))
                rest = (1.0 - conf) / max(len(labels) - 1, 1)
                probs = {lbl: round(conf if lbl == chosen else rest, 6) for lbl in labels}
            else:
                probs = {lbl: (1.0 if lbl == chosen else 0.0) for lbl in labels}
            results.append(DecisionResult(
                question_id=req.question_id,
                chosen=chosen,
                probabilities=probs,
                latency_ms=round(per_q, 2),
            ))
        self.diagnostics.append({"raw_json": raw})
        return results

    # -- DecisionBackend interface -----------------------------------------

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(self, requests: list[DecisionRequest]) -> list[DecisionResult]:
        """Answer all questions for one alarm (all requests share one state)."""
        if not requests:
            return []
        state = self._state_for(requests[0])
        if self._mode == "logprobs":
            return list(await asyncio.gather(
                *(self._decide_logprobs(state, r) for r in requests)
            ))
        return await self._decide_json(state, requests)

    @property
    def provider_name(self) -> str:
        return f"openai-{self._mode}" if self._mode != "logprobs" else "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    async def close(self) -> None:
        if self._oa_client is not None and hasattr(self._oa_client, "close"):
            await self._oa_client.close()
            self._oa_client = None
