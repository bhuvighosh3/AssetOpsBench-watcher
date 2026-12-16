#!/usr/bin/env python3
"""Post-hoc analysis of ``results/qwen_eval_results.json`` (or ``_45.json`` with ``--all``).

* **Council ensembles** – average the saved per-question probability
  distributions of several models (no extra inference).
* **Calibration** – Brier score and expected calibration error (ECE) over
  every typed decision (alarms x 6 questions) per configuration.
* **Escalation gate** – the Watcher resolves an alarm itself when its action
  confidence >= tau and escalates to the Investigator otherwise.  For each
  configuration we report the best operating point: how many alarms are
  auto-resolved, how accurate those auto-resolutions are, and the resulting
  cost per alarm vs. sending everything to the Investigator.

Writes ``results/qwen_analysis.json`` and ``results/qwen_report.md``; with
``--all`` it reads the 45-alarm test-set runs and writes
``results/qwen_analysis_45.json`` and ``results/qwen_report_45.md``.

    python src/evaluation/qwen_analysis.py          # legacy 8 alarms
    python src/evaluation/qwen_analysis.py --all    # 45-alarm test set
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset  # noqa: E402
from evaluation.triage_common import WEIGHTS, score_result  # noqa: E402

GROUND_TRUTHS: dict = load_triage_dataset(legacy_only=True)["ground_truths"]

IN_PATH = ROOT / "results/qwen_eval_results.json"
OUT_JSON = ROOT / "results/qwen_analysis.json"
OUT_MD = ROOT / "results/qwen_report.md"

INVESTIGATOR_COST = 0.30  # $ per alarm (midpoint of README's $0.10-0.50)
YES_T = 0.5
TAUS = [round(0.25 + 0.05 * i, 2) for i in range(14)]


def _pred(qid: str, probs: dict):
    if qid in ("covered_by_wo", "same_root_cause"):
        return probs.get("yes", 0.0) >= YES_T
    best = max(probs, key=probs.__getitem__)
    return int(best.split()[0]) if qid == "urgency" else best


def _truth_label(qid: str, gt, labels):
    if qid in ("covered_by_wo", "same_root_cause"):
        return "yes" if gt else "no"
    if qid == "urgency":
        return next(l for l in labels if int(l.split()[0]) == int(gt))
    return gt


def rescore(results: dict) -> dict:
    """Recompute predictions + scores from stored probabilities."""
    out = {}
    for aid, row in results.items():
        pred = {q: _pred(q, p) for q, p in row["probabilities"].items()}
        out[aid] = {
            "predicted": pred,
            "probabilities": row["probabilities"],
            "ground_truth": GROUND_TRUTHS[aid],
            "scoring": score_result(pred, GROUND_TRUTHS[aid]),
            "latency_s": row.get("latency_s", 0.0),
        }
    return out


def council(entries: list[dict]) -> dict:
    merged = {}
    for aid in entries[0]:
        probs = {}
        for q in entries[0][aid]["probabilities"]:
            agg: dict[str, float] = {}
            for e in entries:
                for k, v in e[aid]["probabilities"][q].items():
                    agg[k] = agg.get(k, 0.0) + v / len(entries)
            probs[q] = agg
        merged[aid] = {
            "probabilities": probs,
            "latency_s": sum(e[aid].get("latency_s", 0.0) for e in entries),
        }
    return rescore(merged)


def calibration(results: dict) -> dict:
    """Brier + 5-bin ECE over every typed decision (top-1 confidence)."""
    confs, hits, brier = [], [], []
    for aid, row in results.items():
        gt = row["ground_truth"]
        for q, p in row["probabilities"].items():
            labels = list(p)
            truth = _truth_label(q, gt[q], labels)
            if q in ("covered_by_wo", "same_root_cause"):
                chosen = "yes" if p.get("yes", 0) >= YES_T else "no"
            else:
                chosen = max(p, key=p.__getitem__)
            confs.append(p[chosen])
            hits.append(1.0 if chosen == truth else 0.0)
            brier.append(sum((p[l] - (1.0 if l == truth else 0.0)) ** 2 for l in labels))
    n = len(confs)
    ece = 0.0
    for b in range(5):
        lo, hi = b / 5, (b + 1) / 5
        idx = [i for i, c in enumerate(confs) if lo < c <= hi or (b == 0 and c == 0)]
        if idx:
            acc = sum(hits[i] for i in idx) / len(idx)
            cf = sum(confs[i] for i in idx) / len(idx)
            ece += len(idx) / n * abs(acc - cf)
    return {
        "n_decisions": n,
        "top1_accuracy": round(sum(hits) / n, 4),
        "mean_confidence": round(sum(confs) / n, 4),
        "ece": round(ece, 4),
        "brier": round(sum(brier) / n, 4),
    }


def escalation(results: dict) -> dict:
    rows = []
    for aid, r in results.items():
        p = r["probabilities"]["action"]
        chosen = max(p, key=p.__getitem__)
        rows.append((p[chosen], chosen == r["ground_truth"]["action"]))
    n = len(rows)
    curve = []
    for t in TAUS:
        resolved = [ok for c, ok in rows if c >= t]
        k = len(resolved)
        # Escalated alarms are assumed to be handled correctly by the Investigator.
        sys_acc = (sum(resolved) + (n - k)) / n
        curve.append({
            "tau": t,
            "auto_resolved": k,
            "auto_accuracy": round(sum(resolved) / k, 3) if k else None,
            "system_action_accuracy": round(sys_acc, 3),
            "cost_per_alarm": round((n - k) / n * INVESTIGATOR_COST, 3),
        })
    # Best operating point: maximise auto-resolution while keeping auto-accuracy >= 0.75.
    ok = [c for c in curve if c["auto_resolved"] and c["auto_accuracy"] >= 0.75]
    best = max(ok, key=lambda c: (c["auto_resolved"], c["auto_accuracy"])) if ok else None
    # Rank quality: does higher confidence mean more likely correct? (AUROC)
    pos = [c for c, okk in rows if okk]
    neg = [c for c, okk in rows if not okk]
    auroc = None
    if pos and neg:
        auroc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
    return {"curve": curve, "best": best, "confidence_auroc": None if auroc is None else round(auroc, 3)}


def summarize(results: dict) -> dict:
    vals = list(results.values())
    n = len(vals)
    return {
        "avg_weighted_score": round(sum(r["scoring"]["weighted_score"] for r in vals) / n, 4),
        "action_correct": sum(r["predicted"]["action"] == r["ground_truth"]["action"] for r in vals),
        "per_field_avg": {f: round(sum(r["scoring"]["fields"][f]["score"] for r in vals) / n, 4) for f in WEIGHTS},
        "avg_latency_s": round(sum(r["latency_s"] for r in vals) / n, 3),
    }


def main() -> None:
    global GROUND_TRUTHS, IN_PATH, OUT_JSON, OUT_MD
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="analyse the 45-alarm test-set runs")
    args = ap.parse_args()
    if args.all:
        GROUND_TRUTHS = load_triage_dataset(split="test")["ground_truths"]
        IN_PATH = ROOT / "results/qwen_eval_results_45.json"
        OUT_JSON = ROOT / "results/qwen_analysis_45.json"
        OUT_MD = ROOT / "results/qwen_report_45.md"
    n_alarms = len(GROUND_TRUTHS)

    data = json.loads(IN_PATH.read_text())
    # Only analyse runs that cover exactly this alarm set (a stale run on a
    # different set would break the councils and cascades below).
    data = {k: v for k, v in data.items() if set(v["results"]) == set(GROUND_TRUTHS)}
    configs: dict[str, dict] = {k: rescore(v["results"]) for k, v in data.items()}

    # Councils: every combination (size >= 2) of models sharing a variant+tag.
    groups: dict[tuple[str, str], list[str]] = {}
    for k in data:
        model, variant, tag = k.split("|")
        groups.setdefault((variant, tag), []).append(model)
    for (variant, tag), models in groups.items():
        for r in range(2, len(models) + 1):
            for combo in itertools.combinations(sorted(models), r):
                name = "council(" + "+".join(m.replace("-Instruct", "") for m in combo) + ")"
                configs[f"{name}|{variant}|{tag}"] = council(
                    [configs[f"{m}|{variant}|{tag}"] for m in combo]
                )

    # Cascades: small model answers; if its action confidence < tau the alarm
    # is re-scored by a bigger model (latency = small + bigger on deferred).
    cascades = {}
    for (variant, tag), models in groups.items():
        for small, big in itertools.permutations(models, 2):
            ps = data[f"{small}|{variant}|{tag}"]["summary"].get("params_b", 0)
            pb = data[f"{big}|{variant}|{tag}"]["summary"].get("params_b", 0)
            if ps >= pb:
                continue
            s_res, b_res = configs[f"{small}|{variant}|{tag}"], configs[f"{big}|{variant}|{tag}"]
            for tau in (0.4, 0.5, 0.6):
                merged, deferred = {}, 0
                for aid in s_res:
                    conf = max(s_res[aid]["probabilities"]["action"].values())
                    if conf >= tau:
                        merged[aid] = dict(s_res[aid])
                    else:
                        deferred += 1
                        merged[aid] = dict(b_res[aid])
                        merged[aid]["latency_s"] = s_res[aid]["latency_s"] + b_res[aid]["latency_s"]
                name = f"cascade({small.replace('-Instruct', '')}→{big.replace('-Instruct', '')},τ={tau})"
                configs[f"{name}|{variant}|{tag}"] = merged
                cascades[f"{name}|{variant}|{tag}"] = deferred

    report = {}
    for k, res in configs.items():
        report[k] = {**summarize(res), "calibration": calibration(res), "escalation": escalation(res)}
        if k in cascades:
            report[k]["deferred_to_big"] = cascades[k]
    OUT_JSON.write_text(json.dumps(report, indent=2))

    ranked = sorted(report.items(), key=lambda kv: -kv[1]["avg_weighted_score"])
    ranked = [kv for kv in ranked if not kv[0].startswith("cascade")][:25] + [
        kv for kv in ranked if kv[0].startswith("cascade")
    ][:8]
    lines = [
        "# Qwen / open-LLM decision backend — results",
        "",
        (f"Benchmark: the {n_alarms}-alarm test set (few-shot examples come only from the separate "
         "8-alarm few-shot pool)" if args.all else "Benchmark: same 8 real triage alarms")
        + ", ground truths, prompts and weights as the Strands v2 / Kev evals. Yes/No threshold 0.5. "
        "Councils are post-hoc probability averages. "
        "Escalation assumes the Investigator resolves every escalated alarm correctly (upper bound)."
        + (" Latency mixes hardware (each run's `device` is in the eval JSON), so compare it "
           "within a model, not across." if args.all else ""),
        "",
        "| Config | Score | Actions | Latency/alarm | ECE ↓ | Brier ↓ | Conf. AUROC | Auto-resolved @ ≥75% acc | Cost/alarm |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k, s in ranked:
        b = s["escalation"]["best"]
        auto = f"{b['auto_resolved']}/{n_alarms} (τ={b['tau']}, acc {b['auto_accuracy']:.2f})" if b else "—"
        cost = f"${b['cost_per_alarm']:.3f}" if b else f"${INVESTIGATOR_COST:.3f}"
        au = s["escalation"]["confidence_auroc"]
        lines.append(
            f"| `{k}` | {s['avg_weighted_score']:.4f} | {s['action_correct']}/{n_alarms} | {s['avg_latency_s']:.2f}s | "
            f"{s['calibration']['ece']:.3f} | {s['calibration']['brier']:.3f} | "
            f"{'—' if au is None else f'{au:.2f}'} | {auto} | {cost} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
