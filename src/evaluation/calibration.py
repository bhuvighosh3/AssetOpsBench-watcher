"""Calibration metrics for decision backends: Brier, log loss, ECE.

All functions take a list of ``(probs, true_label)`` pairs where ``probs`` is
the backend's ``DecisionResult.probabilities`` dict.  Pairs whose true label
is not among the options (e.g. ground truth ``"unknown"`` when the option list
has no "unknown") are skipped, since no option could be right.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

Pair = tuple[dict[str, float], str]


def _norm(probs: dict[str, float]) -> dict[str, float]:
    z = sum(probs.values())
    if z <= 0:
        return {k: 1.0 / len(probs) for k in probs}
    return {k: v / z for k, v in probs.items()}


def _valid(pairs: Iterable[Pair]) -> list[Pair]:
    return [(_norm(p), y) for p, y in pairs if p and y in p]


def brier(pairs: Iterable[Pair]) -> float | None:
    """Multi-class Brier score (0 = perfect, 2 = confidently wrong)."""
    v = _valid(pairs)
    if not v:
        return None
    total = 0.0
    for p, y in v:
        total += sum((q - (1.0 if k == y else 0.0)) ** 2 for k, q in p.items())
    return total / len(v)


def log_loss(pairs: Iterable[Pair], eps: float = 1e-6) -> float | None:
    """Mean negative log-probability of the true answer."""
    v = _valid(pairs)
    if not v:
        return None
    return sum(-math.log(max(p[y], eps)) for p, y in v) / len(v)


def ece(pairs: Iterable[Pair], n_bins: int = 10) -> float | None:
    """Expected calibration error on top-1 confidence (equal-width bins)."""
    v = _valid(pairs)
    if not v:
        return None
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in v:
        top = max(p, key=p.get)  # type: ignore[arg-type]
        conf = p[top]
        idx = min(int(conf * n_bins), n_bins - 1)
        bins[idx].append((conf, 1.0 if top == y else 0.0))
    n = len(v)
    err = 0.0
    for b in bins:
        if b:
            avg_conf = sum(c for c, _ in b) / len(b)
            acc = sum(a for _, a in b) / len(b)
            err += len(b) / n * abs(avg_conf - acc)
    return err


def summarize(pairs_by_question: dict[str, list[Pair]]) -> dict:
    """Per-question and pooled Brier / log loss / ECE, plus n used."""
    out: dict = {"per_question": {}}
    pooled: list[Pair] = []
    for q, pairs in pairs_by_question.items():
        v = _valid(pairs)
        pooled.extend(v)
        out["per_question"][q] = {
            "n": len(v),
            "brier": _r(brier(v)),
            "log_loss": _r(log_loss(v)),
            "ece": _r(ece(v)),
        }
    out["pooled"] = {
        "n": len(pooled),
        "brier": _r(brier(pooled)),
        "log_loss": _r(log_loss(pooled)),
        "ece": _r(ece(pooled)),
    }
    return out


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)
