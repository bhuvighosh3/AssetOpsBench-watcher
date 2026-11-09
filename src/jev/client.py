"""Jev (TypeSafe) typed decision client."""

from __future__ import annotations

import os
import time

import httpx

from .base import DecisionBackend
from .models import DecisionRequest, DecisionResult


class JevClient(DecisionBackend):
    """Calls TypeSafe's Jev REST API for zero-shot typed decisions.

    Env vars: ``JEV_API_KEY``, ``JEV_BASE_URL``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_ms: int = 5000,
    ) -> None:
        self._api_key = api_key or os.environ["JEV_API_KEY"]
        self._base_url = (
            base_url or os.environ.get("JEV_BASE_URL", "https://api.typesafe.ai")
        ).rstrip("/")
        self._timeout = timeout_ms / 1000.0
        self._client: httpx.AsyncClient | None = None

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

    def _build_payload(self, request: DecisionRequest) -> dict:
        payload: dict = {
            "question": request.question_text,
            "question_type": request.question_type,
        }
        if request.options:
            payload["options"] = [
                {"label": o.label, "description": o.description}
                for o in request.options
            ]
        if request.rating_min is not None:
            payload["rating_min"] = request.rating_min
        if request.rating_max is not None:
            payload["rating_max"] = request.rating_max
        if request.context:
            payload["context"] = request.context
        return payload

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        client = await self._get_client()
        payload = self._build_payload(request)

        t0 = time.perf_counter()
        resp = await client.post("/v1/decide", json=payload)
        latency_ms = (time.perf_counter() - t0) * 1000

        resp.raise_for_status()
        body = resp.json()

        return DecisionResult(
            question_id=request.question_id,
            chosen=body.get("chosen", ""),
            probabilities=body.get("probabilities", {}),
            latency_ms=latency_ms,
        )

    async def decide_batch(
        self, requests: list[DecisionRequest]
    ) -> list[DecisionResult]:
        client = await self._get_client()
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
            results.append(
                DecisionResult(
                    question_id=req.question_id,
                    chosen=ans.get("chosen", ""),
                    probabilities=ans.get("probabilities", {}),
                    latency_ms=per_q_latency,
                )
            )
        return results

    @property
    def provider_name(self) -> str:
        return "jev"

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
