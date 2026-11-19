"""Kev typed decision backend for local inference."""

from __future__ import annotations

import os
import time
from typing import Any

from .models import DecisionRequest, DecisionResult
from .strands_backend import StrandsDeciderBackend


class KevDecisionBackend(StrandsDeciderBackend):
    """Calls a self-hosted Kev server using the System One API."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_ms: int = 120000,
    ) -> None:
        super().__init__(
            base_url=base_url or os.environ.get(
                "KEV_BASE_URL", "http://127.0.0.1:8009"
            ),
            timeout_ms=timeout_ms,
        )
        self._model = model or os.environ.get(
            "KEV_MODEL", "kev-latest"
        )

    @property
    def provider_name(self) -> str:
        return "kev"

    @staticmethod
    def _parse_noul(
        answer: dict[str, Any],
    ) -> tuple[str, dict[str, float]]:
        """Convert a noul probability to a binary decision."""
        probability = float(answer["noul"])
        chosen = "yes" if probability >= 0.5 else "no"

        return chosen, {
            "yes": probability,
            "no": 1.0 - probability,
        }

    @staticmethod
    def _parse_score(
        answer: dict[str, Any],
        request: DecisionRequest,
    ) -> tuple[str, dict[str, float]]:
        """Map zero-based score indices to actual rating labels."""
        legend = answer["legend"]
        raw_probabilities = answer["probabilities"]

        probabilities = {
            str(legend[str(index)]): float(probability)
            for index, probability in raw_probabilities.items()
        }

        index = round(float(answer["score"]))
        index = max(0, min(len(legend) - 1, index))
        chosen = str(legend[str(index)])

        return chosen, probabilities

    async def decide_batch(
        self,
        requests: list[DecisionRequest],
    ) -> list[DecisionResult]:
        """Send typed questions to Kev in one HTTP request."""
        if not requests:
            return []

        if any(
            req.context != requests[0].context
            for req in requests
        ):
            raise ValueError(
                "All questions in a batch must share the same context."
            )

        client = await self._get_client()

        payload = {
            "model": self._model,
            "state": self._build_state(requests[0]),
            "questions": {
                req.question_id: self._build_question(req)
                for req in requests
            },
        }

        start = time.perf_counter()
        response = await client.post(
            "/v1/systemone", json=payload
        )
        latency_ms = (time.perf_counter() - start) * 1000

        response.raise_for_status()
        answers = response.json()["answers"]

        results = []

        for req in requests:
            answer = answers[req.question_id]
            chosen, probabilities = self._parse_answer(
                answer, req
            )

            results.append(
                DecisionResult(
                    question_id=req.question_id,
                    chosen=chosen,
                    probabilities=probabilities,
                    latency_ms=latency_ms / len(requests),
                )
            )

        return results
