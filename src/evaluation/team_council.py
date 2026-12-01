#!/usr/bin/env python3
"""Cross-team council: average the saved probabilities of different backends.

Every backend on the team (Strands, Jev, Kev, Laya, Qwen) was scored on the
same 8 alarms and saved per-question probability distributions, so they can
be ensembled post hoc with zero extra inference.

To avoid cherry-picking, a fixed list of councils is declared up front
(``PRE_REGISTERED``), all with equal weights and P(yes) >= 0.5.  We also
report a leave-one-alarm-out (LOO) score where the council is *selected* on
7 alarms and scored on the 8th, and exact paired sign-flip tests against the
highest-scoring single backend as published (Strands few-shot, 0.858).

    PYTHONPATH=src python src/evaluation/team_council.py

Writes ``results/team_council.json`` and ``results/team_council.md``.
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

_DATASET = load_triage_dataset(legacy_only=True)
GROUND_TRUTHS = _DATASET["ground_truths"]

R = ROOT / "results"
ALARMS = list(GROUND_TRUTHS)
URG = ["1 routine", "2 low", "3 moderate", "4 high", "5 critical"]
YN = ("covered_by_wo", "same_root_cause")


def _urgency(d: dict) -> dict:
    out: dict[str, float] = {}
    for k, v in d.items():
        lab = URG[int(str(k).split()[0]) - 1]
        out[lab] = out.get(lab, 0.0) + float(v)
    return out


def load_strands(variant: str) -> dict:
    d = json.loads((R / "strands_v2_results.json").read_text())[variant]["results"]
    out = {}
    for a in ALARMS:
        det, pred = d[a]["details"], d[a]["predicted"]
        p = {q: dict(det[f"{q}_probs"]) for q in ("action", "failure_mode", "failure_code")}
        # Strands' score head returns a scalar, not a distribution: one-hot it.
        u = max(1, min(5, round(det["urgency_raw"])))
        p["urgency"] = {lab: float(i + 1 == u) for i, lab in enumerate(URG)}
        for q in YN:
            y = det.get(f"{q}_noul", 1.0 if pred[q] else 0.0)
            p[q] = {"yes": y, "no": 1 - y}
        out[a] = p
    return out


def load_generic(path: str, variant: str | None = None) -> dict:
    d = json.loads((R / path).read_text())
    d = d[variant]["results"] if variant else d["results"]
    out = {}
    for a in ALARMS:
        p = {}
        for q, v in d[a]["probabilities"].items():
            q = q.replace("_probs", "")
            v = dict(v)
            p[q] = _urgency(v) if q == "urgency" else v
        out[a] = p
    return out


def load_qwen(key: str) -> dict:
    d = json.loads((R / "qwen_eval_results.json").read_text())[key]["results"]
    return {
        a: {q: (_urgency(v) if q == "urgency" else v) for q, v in d[a]["probabilities"].items()}
        for a in ALARMS
    }


BACKENDS = {
    "strands few-shot": lambda: load_strands("strands-v2-fewshot"),
    "strands zero-shot": lambda: load_strands("strands-v2-zeroshot"),
    "jev zero-shot": lambda: load_generic("jev_eval_results.json"),
    "kev few-shot-only": lambda: load_generic("kev_all_variants_results.json", "kev-v2-fewshot-only"),
    "qwen 3B few-shot": lambda: load_qwen("Qwen2.5-3B-Instruct|v2-fewshot|debias4"),
    "qwen 1.5B few-shot-only": lambda: load_qwen("Qwen2.5-1.5B-Instruct|v2-fewshot-only|debias4"),
    "laya": lambda: load_generic("laya_eval_results.json"),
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
        p = {}
        for q in data[names[0]][a]:
            agg: dict[str, float] = {}
            for n in names:
                for k, v in data[n][a][q].items():
                    agg[k] = agg.get(k, 0.0) + v / len(names)
            p[q] = agg
        res[a] = score_result(predict(p), GROUND_TRUTHS[a])
    return res


def signflip(diffs: list[float]) -> float:
    obs = abs(sum(diffs))
    hits = sum(
        abs(sum(s * d for s, d in zip(signs, diffs))) >= obs - 1e-12
        for signs in itertools.product((1, -1), repeat=len(diffs))
    )
    return hits / 2 ** len(diffs)


def main() -> None:
    data = {n: f() for n, f in BACKENDS.items()}
    st = json.loads((R / "strands_v2_results.json").read_text())["strands-v2-fewshot"]["results"]
    ref = [st[a]["scoring"]["weighted_score"] for a in ALARMS]  # as published (0.858)
    ref_mean = sum(ref) / len(ref)

    def row(names):
        per = council(data, names)
        scores = [per[a]["weighted_score"] for a in ALARMS]
        diffs = [s - r for s, r in zip(scores, ref)]
        return {
            "members": names,
            "score": round(sum(scores) / 8, 4),
            "actions": int(sum(per[a]["fields"]["action"]["score"] for a in ALARMS)),
            "vs_strands_fewshot_diff": round(sum(diffs) / 8, 4),
            "vs_strands_fewshot_p": round(signflip(diffs), 4),
            "wins_ties_losses": [sum(d > 1e-9 for d in diffs), sum(abs(d) <= 1e-9 for d in diffs),
                                 sum(d < -1e-9 for d in diffs)],
            "per_alarm": dict(zip(ALARMS, scores)),
        }

    singles = [row([n]) for n in BACKENDS]
    pre = [row(c) for c in PRE_REGISTERED]

    pool = [list(c) for r in range(2, 6) for c in itertools.combinations(BACKENDS, r)]
    cache = {tuple(c): council(data, c) for c in pool}
    loo, picks = [], []
    for held in ALARMS:
        train = [a for a in ALARMS if a != held]
        best = max(pool, key=lambda c: (sum(cache[tuple(c)][a]["weighted_score"] for a in train), -len(c)))
        picks.append(best)
        loo.append(cache[tuple(best)][held]["weighted_score"])
    loo_diffs = [s - r for s, r in zip(loo, ref)]
    loo_row = {
        "score": round(sum(loo) / 8, 4),
        "vs_strands_fewshot_diff": round(sum(loo_diffs) / 8, 4),
        "vs_strands_fewshot_p": round(signflip(loo_diffs), 4),
        "picked": [" + ".join(p) for p in picks],
    }

    out = {"reference_strands_fewshot": round(ref_mean, 4), "singles_yes_at_0.5": singles,
           "pre_registered": pre, "loo_selected": loo_row}
    (R / "team_council.json").write_text(json.dumps(out, indent=2))

    md = [
        "# Cross-team council",
        "",
        "Post-hoc ensembles of the team's saved per-question probabilities (equal weights, P(yes) ≥ 0.5; "
        "Strands urgency is one-hot because its score head returns a scalar). Same 8 alarms as every backend. "
        f"Reference: Strands few-shot as published = **{ref_mean:.3f}**. "
        "p = exact paired sign-flip test vs that reference (n = 8).",
        "",
        "## Pre-registered councils",
        "",
        "| Council | Score | Actions | Δ vs Strands few-shot | p | W/T/L |",
        "|---|---|---|---|---|---|",
    ]
    for r in pre:
        w, t, l = r["wins_ties_losses"]
        md.append(f"| {' + '.join(r['members'])} | **{r['score']:.3f}** | {r['actions']}/8 | "
                  f"{r['vs_strands_fewshot_diff']:+.3f} | {r['vs_strands_fewshot_p']:.3f} | {w}/{t}/{l} |")
    md += [
        "",
        f"**Leave-one-out selected council** (chosen on 7 alarms, scored on the 8th, over all "
        f"{len(pool)} combinations of 2–5 backends): **{loo_row['score']:.3f}** "
        f"(Δ {loo_row['vs_strands_fewshot_diff']:+.3f}, p = {loo_row['vs_strands_fewshot_p']:.3f}).",
        "",
        "## Single backends re-scored under the same rule (P(yes) ≥ 0.5)",
        "",
        "| Backend | Score | Actions |",
        "|---|---|---|",
    ]
    for r in singles:
        md.append(f"| {r['members'][0]} | {r['score']:.3f} | {r['actions']}/8 |")
    md += ["", "Strands and Kev were published with P(yes) ≥ 0.3, which is why their single scores here "
           "are lower (0.845, 0.673) than in their own results files (0.858, 0.748)."]
    (R / "team_council.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
