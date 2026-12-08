"""ClassicalDecisionBackend: logistic regression / gradient boosting in the Watcher."""

from __future__ import annotations

import os
import time
from pathlib import Path

from classical_baseline import HEADS
from classical_baseline.features import featurize
from jev.base import DecisionBackend
from jev.models import DecisionRequest, DecisionResult


def head_for(question_id: str) -> str:
    """Map ``"action"`` or ``"ALR-CH6-001_action"`` to a head name."""
    for h in sorted(HEADS, key=len, reverse=True):
        if question_id == h or question_id.endswith("_" + h):
            return h
    raise ValueError(f"cannot map question {question_id!r} to a head; expected one of {HEADS}")


def _request_labels(req: DecisionRequest) -> list[str]:
    if req.question_type == "multiple_choice" and req.options:
        return [o.label for o in req.options]
    if req.question_type == "rating":
        return [str(i) for i in range((req.rating_min or 1), (req.rating_max or 5) + 1)]
    return ["yes", "no"]


class ClassicalDecisionBackend(DecisionBackend):
    """Answers all six questions for an alarm from one feature vector.

    Each model's distribution is restricted to the options the request offers
    and renormalised; options the model never saw in training get zero, and
    if none of the options were seen the answer is uniform.
    """

    def __init__(self, kind: str = "logreg", checkpoint_path: str | None = None) -> None:
        self._kind = kind
        default = Path(os.environ.get("CLASSICAL_CHECKPOINT_DIR", "checkpoints/classical")) / kind
        self._path = Path(checkpoint_path) if checkpoint_path else default
        self._bundle: dict | None = None

    def _load(self) -> dict:
        if self._bundle is None:
            import joblib

            path = self._path / "model.joblib" if self._path.is_dir() else self._path
            self._bundle = joblib.load(path)
        return self._bundle

    def predict_contexts(self, contexts: list[dict]) -> list[dict[str, dict[str, float]]]:
        """Full per-head distributions (over each model's training classes)."""
        b = self._load()
        x = b["vectorizer"].transform([featurize(c) for c in contexts])
        if b["kind"] == "gboost":
            x = x.toarray()
        out: list[dict[str, dict[str, float]]] = [{} for _ in contexts]
        for h in HEADS:
            probs = b["models"][h].predict_proba(x)
            for i, row in enumerate(probs):
                out[i][h] = dict(zip(b["classes"][h], (float(p) for p in row)))
        return out

    async def decide(self, request: DecisionRequest) -> DecisionResult:
        return (await self.decide_batch([request]))[0]

    async def decide_batch(self, requests: list[DecisionRequest]) -> list[DecisionResult]:
        if not requests:
            return []
        t0 = time.perf_counter()
        dist = self.predict_contexts([requests[0].context])[0]  # one alarm, shared context
        per_q_ms = (time.perf_counter() - t0) * 1000 / len(requests)
        results = []
        for req in requests:
            labels = _request_labels(req)
            raw = {lbl: dist[head_for(req.question_id)].get(lbl, 0.0) for lbl in labels}
            z = sum(raw.values())
            probs = {k: (v / z if z > 0 else 1.0 / len(labels)) for k, v in raw.items()}
            results.append(DecisionResult(
                question_id=req.question_id,
                chosen=max(probs, key=probs.get),  # type: ignore[arg-type]
                probabilities={k: round(v, 6) for k, v in probs.items()},
                latency_ms=round(per_q_ms, 4),
            ))
        return results

    @property
    def provider_name(self) -> str:
        return self._kind
