#!/usr/bin/env python3
"""Cross-team council on the 45-alarm benchmark.

Same method as team_council.py but using the expanded 45-alarm eval set.
Every backend saved per-question probability distributions, so councils
are computed post hoc with zero extra inference.

    PYTHONPATH=src python src/evaluation/team_council_45.py

Writes ``results/team_council_45.json`` and ``results/team_council_45.md``.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset  # noqa: E402
from evaluation.triage_common import score_result  # noqa: E402

_DATASET = load_triage_dataset(legacy_only=False)
GROUND_TRUTHS = _DATASET["ground_truths"]

R = ROOT / "results"
ALARMS = list(GROUND_TRUTHS)
N = len(ALARMS)
URG = ["1 routine", "2 low", "3 moderate", "4 high", "5 critical"]
YN = ("covered_by_wo", "same_root_cause")


def _urgency(d: dict) -> dict:
    out: dict[str, float] = {}
    for k, v in d.items():
        s = str(k).split()[0]
        idx = int(s) - 1 if s.isdigit() else 0
        lab = URG[max(0, min(4, idx))]
        out[lab] = out.get(lab, 0.0) + float(v)
    return out


def _normalise_probs(raw: dict) -> dict:
    """Normalise probability keys: strip _probs suffix, normalise urgency."""
    out = {}
    for k, v in raw.items():
        q = k.replace("_probs", "")
        v = dict(v)
        out[q] = _urgency(v) if q == "urgency" else v
    return out


def load_strands(variant: str) -> dict:
    d = json.loads((R / "strands_v2_results_45.json").read_text())[variant]["results"]
    out = {}
    for a in ALARMS:
        det, pred = d[a]["details"], d[a]["predicted"]
        p = {}
        for q in ("action", "failure_mode", "failure_code"):
            key = f"{q}_probs"
            if key in det:
                p[q] = dict(det[key])
        u = max(1, min(5, round(det["urgency_raw"])))
        p["urgency"] = {lab: float(i + 1 == u) for i, lab in enumerate(URG)}
        for q in YN:
            y = det.get(f"{q}_noul", 1.0 if pred[q] else 0.0)
            p[q] = {"yes": y, "no": 1 - y}
        out[a] = p
    return out


def load_generic(path: str, variant: str | None = None) -> dict:
    d = json.loads((R / path).read_text())
    if variant:
        d = d[variant]["results"]
    elif "benchmark" in d:
        d = d["benchmark"]["results"]
    else:
        d = d["results"]
    out = {}
    for a in ALARMS:
        if a not in d:
            continue
        out[a] = _normalise_probs(d[a]["probabilities"])
    return out


def load_qwen(key: str) -> dict:
    d = json.loads((R / "qwen_eval_results_45.json").read_text())[key]["results"]
    return {
        a: _normalise_probs(d[a]["probabilities"])
        for a in ALARMS if a in d
    }


BACKENDS = {
    "strands few-shot": lambda: load_strands("strands-v2-fewshot"),
    "strands zero-shot": lambda: load_strands("strands-v2-zeroshot"),
    "jev zero-shot": lambda: load_generic("jev_eval_results.json"),
    "kev few-shot-only": lambda: load_generic("kev_eval_results.json", "kev-v2-fewshot-only"),
    "qwen 3B few-shot": lambda: load_qwen("Qwen2.5-3B-Instruct|v2-fewshot|debias4"),
    "qwen 1.5B few-shot-only": lambda: load_qwen("Qwen2.5-1.5B-Instruct|v2-fewshot-only|debias4"),
    "laya": lambda: load_generic("laya_eval_results_45.json"),
    "bert": lambda: load_generic("bert_eval_laya_45.json"),
    "logreg": lambda: load_generic("classical_eval_logreg_45.json"),
    "gboost": lambda: load_generic("classical_eval_gboost_45.json"),
    "jevos": lambda: load_generic("decision_eval_jevos_45.json"),
}

PRE_REGISTERED = [
    ["strands few-shot", "jev zero-shot"],
    ["strands few-shot", "jev zero-shot", "kev few-shot-only"],
    ["strands few-shot", "jev zero-shot", "qwen 3B few-shot"],
    ["strands few-shot", "jev zero-shot", "kev few-shot-only", "qwen 3B few-shot"],
    ["jev zero-shot", "qwen 3B few-shot"],
    ["jev zero-shot", "kev few-shot-only", "qwen 3B few-shot"],
    ["strands few-shot", "strands zero-shot", "jev zero-shot", "kev few-shot-only",
     "qwen 3B few-shot", "qwen 1.5B few-shot-only"],
    ["jev zero-shot", "bert"],
    ["strands few-shot", "jev zero-shot", "bert"],
    ["jev zero-shot", "bert", "logreg"],
]


def predict(p: dict) -> dict:
    out = {}
    for q, v in p.items():
        if q in YN:
            out[q] = v.get("yes", 0.0) >= 0.5
        else:
            best = max(v, key=v.get)
            out[q] = int(best.split()[0]) if q == "urgency" else best
    return out


def council(data: dict, names: list[str]) -> dict[str, dict]:
    res = {}
    for a in ALARMS:
        if any(a not in data[n] for n in names):
            continue
        p = {}
        for q in data[names[0]][a]:
            agg: dict[str, float] = {}
            for n in names:
                for k, v in data[n][a][q].items():
                    agg[k] = agg.get(k, 0.0) + v / len(names)
            p[q] = agg
        res[a] = score_result(predict(p), GROUND_TRUTHS[a])
    return res


def signflip(diffs: list[float], n_samples: int = 100_000) -> float:
    """Monte Carlo sign-flip test (exact is infeasible for n=45)."""
    import random
    obs = abs(sum(diffs))
    rng = random.Random(42)
    hits = 0
    for _ in range(n_samples):
        s = sum(d * rng.choice((1, -1)) for d in diffs)
        if abs(s) >= obs - 1e-12:
            hits += 1
    return hits / n_samples


def main() -> None:
    print(f"Loading {len(BACKENDS)} backends on {N} alarms...")
    data = {n: f() for n, f in BACKENDS.items()}
    for n, d in data.items():
        print(f"  {n}: {len(d)} alarms loaded")

    ref_data = json.loads((R / "strands_v2_results_45.json").read_text())["strands-v2-fewshot"]["results"]
    ref = [ref_data[a]["scoring"]["weighted_score"] for a in ALARMS]
    ref_mean = sum(ref) / N

    def row(names):
        per = council(data, names)
        scored_alarms = [a for a in ALARMS if a in per]
        scores = [per[a]["weighted_score"] for a in scored_alarms]
        ref_scores = [ref_data[a]["scoring"]["weighted_score"] for a in scored_alarms]
        diffs = [s - r for s, r in zip(scores, ref_scores)]
        n_scored = len(scored_alarms)
        return {
            "members": names,
            "n_alarms": n_scored,
            "score": round(sum(scores) / n_scored, 4),
            "actions": int(sum(per[a]["fields"]["action"]["score"] for a in scored_alarms)),
            "vs_strands_fewshot_diff": round(sum(diffs) / n_scored, 4),
            "vs_strands_fewshot_p": round(signflip(diffs), 4),
            "wins_ties_losses": [sum(d > 1e-9 for d in diffs), sum(abs(d) <= 1e-9 for d in diffs),
                                 sum(d < -1e-9 for d in diffs)],
        }

    singles = [row([n]) for n in BACKENDS]
    pre = [row(c) for c in PRE_REGISTERED]

    out = {
        "n_alarms": N,
        "reference_strands_fewshot": round(ref_mean, 4),
        "singles_yes_at_0.5": singles,
        "pre_registered": pre,
    }
    (R / "team_council_45.json").write_text(json.dumps(out, indent=2))

    md = [
        "# Cross-team council (45 alarms)",
        "",
        f"Post-hoc ensembles of the team's saved per-question probabilities (equal weights, P(yes) ≥ 0.5). "
        f"All {N} alarms from the expanded benchmark. "
        f"Reference: Strands few-shot = **{ref_mean:.3f}**. "
        f"p = Monte Carlo sign-flip test vs that reference (n = {N}, 100k samples).",
        "",
        "## Pre-registered councils",
        "",
        f"| Council | Score | Actions | Δ vs Strands few-shot | p | W/T/L |",
        "|---|---|---|---|---|---|",
    ]
    for r in pre:
        w, t, l = r["wins_ties_losses"]
        md.append(f"| {' + '.join(r['members'])} | **{r['score']:.3f}** | {r['actions']}/{N} | "
                  f"{r['vs_strands_fewshot_diff']:+.3f} | {r['vs_strands_fewshot_p']:.3f} | {w}/{t}/{l} |")
    md += [
        "",
        "## Single backends re-scored under the same rule (P(yes) ≥ 0.5)",
        "",
        f"| Backend | Score | Actions |",
        "|---|---|---|",
    ]
    for r in singles:
        md.append(f"| {r['members'][0]} | {r['score']:.3f} | {r['actions']}/{N} |")
    (R / "team_council_45.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
