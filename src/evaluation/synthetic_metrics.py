"""Score any decision backend on the held-out synthetic test alarms.

The 8-alarm benchmark is too small for calibration or miss-rate numbers, so
backends are also scored on the synthetic test split written by
``bert_baseline.data`` (same generator and rule labels Laya trains on).

Every backend is scored from the same input: for each test alarm, a dict
``{head: {label: probability}}`` over the labels the Watcher question offers.
"""

from __future__ import annotations

from collections import Counter

from evaluation import calibration

HEADS = ["action", "failure_mode", "failure_code", "urgency", "covered_by_wo", "same_root_cause"]
ESCALATE = {"wake_investigator", "alert_human"}


def watcher_requests(record: dict):
    """The Watcher's own 6 DecisionRequests for a synthetic test record."""
    from agent.watcher_agent.context import TriageContext
    from agent.watcher_agent.questions import build_triage_batch

    ctx = TriageContext(**record["raw_ctx"])
    return build_triage_batch(record["raw_alarm"], ctx).requests


def head_of(question_id: str) -> str:
    for h in sorted(HEADS, key=len, reverse=True):
        if question_id == h or question_id.endswith("_" + h):
            return h
    raise ValueError(question_id)


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for lbl in labels:
        tp = sum(t == lbl and p == lbl for t, p in zip(y_true, y_pred))
        fp = sum(t != lbl and p == lbl for t, p in zip(y_true, y_pred))
        fn = sum(t == lbl and p != lbl for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def score(records: list[dict], dists: list[dict[str, dict[str, float]]]) -> dict:
    """Accuracy, macro-F1, calibration per head; action miss/noise rates."""
    out: dict = {"n_alarms": len(records), "per_head": {}}
    pairs_by_head: dict[str, list] = {h: [] for h in HEADS}
    for h in HEADS:
        y_true = [r["labels"][h] for r in records]
        y_pred = [max(d[h], key=d[h].get) for d in dists]
        pairs_by_head[h] = [(d[h], y) for d, y in zip(dists, y_true)]
        out["per_head"][h] = {
            "accuracy": round(sum(t == p for t, p in zip(y_true, y_pred)) / len(records), 4),
            "macro_f1": round(_macro_f1(y_true, y_pred), 4),
        }
    cal = calibration.summarize(pairs_by_head)
    for h in HEADS:
        out["per_head"][h].update({k: cal["per_question"][h][k] for k in ("brier", "log_loss", "ece")})
    out["pooled_calibration"] = cal["pooled"]
    out["mean_accuracy"] = round(sum(v["accuracy"] for v in out["per_head"].values()) / len(HEADS), 4)

    # Proposal-facing numbers for the action question.
    t = [r["labels"]["action"] for r in records]
    p = [max(d["action"], key=d["action"].get) for d in dists]
    should_escalate = [i for i, x in enumerate(t) if x in ESCALATE]
    out["action"] = {
        "confusion": {f"{a}->{b}": c for (a, b), c in sorted(Counter(zip(t, p)).items())},
        # True escalations the model let through as ignore/keep_watching.
        "missed_escalation_rate": round(
            sum(p[i] not in ESCALATE for i in should_escalate) / max(len(should_escalate), 1), 4),
        "alert_human_recall": round(
            sum(pi == "alert_human" for ti, pi in zip(t, p) if ti == "alert_human")
            / max(sum(ti == "alert_human" for ti in t), 1), 4),
        "escalation_rate_pred": round(sum(x in ESCALATE for x in p) / len(p), 4),
        "escalation_rate_true": round(sum(x in ESCALATE for x in t) / len(t), 4),
    }
    return out


def format_row(name: str, s: dict) -> str:
    ph = s["per_head"]
    return (f"{name:<30}{s['mean_accuracy']:>8.3f}"
            + "".join(f"{ph[h]['accuracy']:>8.3f}" for h in HEADS)
            + f"{s['pooled_calibration']['brier']:>8.3f}{s['pooled_calibration']['ece']:>7.3f}"
            + f"{s['action']['missed_escalation_rate']:>8.3f}")


HEADER = (f"{'model':<30}{'mean':>8}{'action':>8}{'FM':>8}{'FC':>8}{'urg':>8}{'WO':>8}{'root':>8}"
          f"{'Brier':>8}{'ECE':>7}{'missEsc':>8}")
