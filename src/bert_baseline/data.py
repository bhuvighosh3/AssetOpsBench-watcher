"""Data for the plain ModernBERT baseline.

Training data comes from Laya's own synthetic generator and rule labeller
(``laya.datagen``), so both encoders learn from identical alarms and labels.
We split *by alarm* (80/10/10) and keep one record per alarm with all six
labels, because the plain model answers all six questions from one input.

Two input formats (``--input-format``):

``laya`` (default)
    Exactly the alarm context Laya's serializer writes (``[EQUIPMENT]``,
    ``[ALARM]``, ``[SENSORS]``, ``[WORK_ORDERS]``, ``[OTHER_ALARMS]``), plus the
    alarm description (which Laya gets inside its question text).  No question,
    no options.  This is the clean ablation of the typed interface.

``full``
    Adds the alarm state, each work order's failure code and equipment, and
    the equipment of each other active alarm.  The synthetic labels for
    covered_by_wo and same_root_cause depend on those fields, which the
    ``laya`` format leaves out.
"""

from __future__ import annotations

import dataclasses
import json
import random
from pathlib import Path
from typing import Any

from bert_baseline import HEADS

ACTIONS = ["ignore", "keep_watching", "wake_investigator", "alert_human"]
FAILURE_CODES = [f"FC{i:03d}" for i in range(1, 11)]
URGENCY = ["1", "2", "3", "4", "5"]
YES_NO = ["yes", "no"]

# Benchmark failure-mode options per equipment class (the team's FMEA file, used
# by alarm_loader / triage_common).  Added to the vocabulary so every benchmark
# option list maps onto it, including classes the synthetic generator lacks (AHU).
_FMEA_FILE = (Path(__file__).resolve().parents[1] / "couchdb" / "scenarios_data"
              / "shared" / "fmea" / "failure_modes_expanded.json")


def _benchmark_failure_modes() -> list[str]:
    if not _FMEA_FILE.exists():
        return []
    out: list[str] = []
    for rec in json.loads(_FMEA_FILE.read_text()):
        for m in rec.get("failure_modes", []):
            if m not in out:
                out.append(m)
    return out


def label_vocab() -> dict[str, list[str]]:
    """Fixed label set for every head (the 'standard classification head')."""
    from laya.datagen.fmea_knowledge import EQUIPMENT_CLASSES, get_failure_modes

    modes: list[str] = []
    for c in EQUIPMENT_CLASSES:
        for m in get_failure_modes(c):
            if m not in modes:
                modes.append(m)
    for m in _benchmark_failure_modes():
        if m not in modes:
            modes.append(m)
    if "unknown" not in modes:
        modes.append("unknown")
    return {
        "action": ACTIONS,
        "failure_mode": modes,
        "failure_code": FAILURE_CODES,
        "urgency": URGENCY,
        "covered_by_wo": YES_NO,
        "same_root_cause": YES_NO,
    }


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def _laya_context_lines(context: dict[str, Any]) -> list[str]:
    """Laya's serializer output with the question/type/options lines removed."""
    from jev.models import DecisionRequest
    from laya.tokenization import serialize_request

    dummy = DecisionRequest(question_id="x", question_text="", question_type="yes_no", context=context)
    keep = []
    for line in serialize_request(dummy).split("\n"):
        if line.startswith(("[QUESTION]", "[TYPE]", "[OPTIONS]", "[RANGE]")):
            continue
        keep.append(line)
    return keep


def serialize_context(context: dict[str, Any], input_format: str = "laya") -> str:
    """Turn a Watcher request context into the plain model's input text.

    ``context`` has the shape built by ``agent.watcher_agent.questions``:
    ``{"alarm": {...}, "equipment_class": str, "open_work_orders": [...],
    "other_active_alarms": [...]}``.
    """
    alarm = context.get("alarm", {}) or {}
    lines = [f"[DESCRIPTION] {alarm.get('description', '')}"]
    lines += _laya_context_lines(context)
    if input_format == "laya":
        return "\n".join(lines)
    if input_format != "full":
        raise ValueError(f"unknown input_format {input_format!r}")

    lines.append(f"[STATE] {alarm.get('state', 'unknown')}")
    wos = context.get("open_work_orders", []) or []
    if wos:
        parts = []
        for wo in wos[:3]:
            parts.append(
                f"{wo.get('description', '')} (equipment={wo.get('equipment_id', '?')}, "
                f"failurecode={wo.get('failurecode') or 'none'})"
            )
        lines.append(f"[WO_DETAILS] {'; '.join(parts)}")
    other = context.get("other_active_alarms", []) or []
    if other:
        eq_id = alarm.get("equipment_id", "")
        parts = []
        for a in other[:3]:
            same = "same equipment" if a.get("equipment_id") == eq_id else f"on {a.get('equipment_id', '?')}"
            parts.append(f"{a.get('description', '')} ({same})")
        lines.append(f"[OTHER_ALARM_DETAILS] {'; '.join(parts)}")
    return "\n".join(lines)


def context_from_synthetic(alarm: dict[str, Any], ctx: Any) -> dict[str, Any]:
    """Watcher-style context for a synthetic (alarm, TriageContext) pair.

    Same fields as ``agent.watcher_agent.questions._build_context_summary`` plus
    ``state``, WO ``equipment_id`` and other-alarm ``equipment_id`` (used only by
    the ``full`` format).
    """
    return {
        "alarm": {
            k: alarm.get(k) for k in (
                "alert_id", "equipment_id", "rule_id", "severity", "state", "description",
                "sensor_snapshot", "alarm_count_7d", "previous_repair_rate",
            )
        },
        "equipment_class": ctx.equipment_class,
        "open_work_orders": [
            {k: wo.get(k) for k in ("wonum", "description", "status", "failurecode", "equipment_id")}
            for wo in ctx.open_work_orders
        ],
        "other_active_alarms": [
            {k: a.get(k) for k in ("alert_id", "rule_id", "description", "equipment_id")}
            for a in ctx.other_active_alarms
        ],
    }


_ALERT_DIR = Path(__file__).resolve().parents[1] / "couchdb" / "scenarios_data" / "shared" / "alert"


def _repo_rule_ids() -> dict[str, str]:
    """alert_id -> rule_id from the repo's alarm files (the benchmark dicts omit it)."""
    out: dict[str, str] = {}
    for f in _ALERT_DIR.glob("alarms_*.json"):
        for a in json.loads(f.read_text()):
            out[a["alert_id"]] = a.get("rule_id", "")
    return out


def context_from_benchmark(alarm_id: str, alarm: dict[str, Any], all_alarms: dict[str, dict]) -> dict[str, Any]:
    """Watcher-style context for one benchmark alarm (``alarm_loader`` record).

    ``all_alarms`` is used to look up related alarms' descriptions; pass
    ``load_triage_dataset(split="all")["alarms"]`` so every reference resolves.
    """
    wos = []
    if alarm.get("related_wo"):
        wos.append({"description": alarm["related_wo"], "status": "open", "equipment_id": alarm["equipment_id"]})
    other = []
    for rid in alarm.get("related_alarms", []):
        ra = all_alarms.get(rid, {})
        other.append({
            "alert_id": rid,
            "description": ra.get("description", rid),
            "equipment_id": ra.get("equipment_id", alarm["equipment_id"]),
        })
    return {
        "alarm": {
            "alert_id": alarm_id,
            "equipment_id": alarm["equipment_id"],
            "rule_id": alarm.get("rule_id") or _repo_rule_ids().get(alarm_id, ""),
            "severity": alarm["severity"],
            "state": alarm.get("state", "active"),
            "description": alarm["description"],
            "sensor_snapshot": alarm.get("sensor_snapshot", {}),
            "alarm_count_7d": alarm.get("alarm_count_7d", 0),
            "previous_repair_rate": alarm.get("previous_repair_rate", 0.0),
        },
        "equipment_class": alarm["eq_class"],
        "open_work_orders": wos,
        "other_active_alarms": other,
    }


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------


def _labels_for(alarm: dict[str, Any], ctx: Any) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    from laya.datagen.labeler import label_alarm

    prefix = f"{alarm['alert_id']}_"
    labels, soft = {}, {}
    for req, res in label_alarm(alarm, ctx):
        head = req.question_id[len(prefix):]
        labels[head] = res.chosen
        soft[head] = res.probabilities
    missing = set(HEADS) - set(labels)
    if missing:
        raise RuntimeError(f"labeler did not produce {missing}")
    return labels, soft


def build_records(n_alarms: int = 5000, seed: int = 42) -> list[dict[str, Any]]:
    """One record per synthetic alarm: raw alarm + context + six labels."""
    from laya.datagen.synthetic_alarms import generate_synthetic_alarms

    records = []
    for alarm, ctx in generate_synthetic_alarms(n=n_alarms, seed=seed):
        labels, soft = _labels_for(alarm, ctx)
        records.append({
            "alarm_id": alarm["alert_id"],
            "equipment_class": ctx.equipment_class,
            "context": context_from_synthetic(alarm, ctx),
            "failure_mode_options": list(ctx.failure_modes),
            "labels": labels,
            "soft_labels": soft,
            # Raw generator output, so other backends (e.g. OpenAI) can rebuild
            # the exact Watcher questions for the same alarms.
            "raw_alarm": alarm,
            "raw_ctx": dataclasses.asdict(ctx),
        })
    return records


def write_splits(
    out_dir: str = "data/bert_baseline",
    n_alarms: int = 5000,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> dict[str, int]:
    """Generate records and write train/val/test JSONL, split by alarm."""
    records = build_records(n_alarms, seed)
    random.Random(seed).shuffle(records)
    n = len(records)
    n_train, n_val = int(n * ratios[0]), int(n * ratios[1])
    splits = {
        "train": records[:n_train],
        "val": records[n_train:n_train + n_val],
        "test": records[n_train + n_val:],
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    (out / "label_vocab.json").write_text(json.dumps(label_vocab(), indent=2))
    return {k: len(v) for k, v in splits.items()}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate plain-BERT train/val/test splits")
    ap.add_argument("--out-dir", default="data/bert_baseline")
    ap.add_argument("--n-alarms", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print(write_splits(a.out_dir, a.n_alarms, a.seed))
