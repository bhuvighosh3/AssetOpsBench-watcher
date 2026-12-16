#!/usr/bin/env python3
"""Cross-team council: average the saved probabilities of different backends.

Every backend on the team saved per-question probability distributions for
each alarm, so they can be ensembled post hoc with zero extra inference.

Two benchmarks are supported:

* default -- the legacy 8 alarms. Inputs are the files the original council
  was published from; Jev and Laya were later re-run on 45 alarms, so their
  8-alarm originals are pinned under ``results/legacy8/``.
* ``--all`` -- the 45-alarm test set (few-shot examples come only from the
  separate 8-alarm few-shot pool, so there is no test-answer leakage).

To avoid cherry-picking, a fixed list of councils is declared up front
(``PRE_REGISTERED``), all with equal weights and P(yes) >= 0.5.  We also
report a leave-one-alarm-out (LOO) score where the council is *selected* on
n-1 alarms and scored on the held-out one, and exact paired sign-flip tests
plus paired-bootstrap CIs against the reference single backend as published
(Strands few-shot on the 8 alarms, Jev zero-shot on the 45).

    PYTHONPATH=src python src/evaluation/team_council.py          # 8 alarms
    PYTHONPATH=src python src/evaluation/team_council.py --all    # 45 alarms

Writes ``results/team_council.{json,md}`` or ``results/team_council_45_vs_jev.{json,md}``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset  # noqa: E402
from evaluation.triage_common import score_result  # noqa: E402

R = ROOT / "results"
OUT_DIR = R  # where team_council{,_45_vs_jev}.{json,md} are written
URG = ["1 routine", "2 low", "3 moderate", "4 high", "5 critical"]
YN = ("covered_by_wo", "same_root_cause")
SEED = 20261215
N_BOOT = 10_000
SCALE = 10_000  # weighted scores are stored to 4 dp -> exact integers

# Set by configure(): the alarm set and its ground truths.
GROUND_TRUTHS: dict = {}
ALARMS: list[str] = []


def _urgency(d: dict) -> dict:
    out: dict[str, float] = {}
    for k, v in d.items():
        lab = URG[int(str(k).split()[0]) - 1]
        out[lab] = out.get(lab, 0.0) + float(v)
    return out


def _results(path: str, *keys: str) -> dict:
    d = json.loads((R / path).read_text())
    for k in keys:
        d = d[k]
    return d


def load_strands(path: str, variant: str) -> dict:
    d = _results(path, variant, "results")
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


def load_generic(path: str, *keys: str) -> dict:
    d = _results(path, *keys, "results")
    out = {}
    for a in ALARMS:
        p = {}
        for q, v in d[a]["probabilities"].items():
            q = q.replace("_probs", "")
            v = dict(v)
            p[q] = _urgency(v) if q == "urgency" else v
        out[a] = p
    return out


def published(path: str, *keys: str) -> list[float]:
    """Per-alarm weighted scores exactly as stored in the backend's own file."""
    d = _results(path, *keys, "results")
    return [float(d[a]["scoring"]["weighted_score"]) for a in ALARMS]


# --------------------------------------------------------------------------
# Benchmarks
# --------------------------------------------------------------------------
QWEN_8 = "qwen_eval_results.json"
QWEN_45 = "qwen_eval_results_45.json"

LEGACY = {
    "tag": "",
    "backends": {
        "strands few-shot": lambda: load_strands("strands_v2_results.json", "strands-v2-fewshot"),
        "strands zero-shot": lambda: load_strands("strands_v2_results.json", "strands-v2-zeroshot"),
        "jev zero-shot": lambda: load_generic("legacy8/jev_eval_results.json"),
        "kev few-shot-only": lambda: load_generic("kev_all_variants_results.json", "kev-v2-fewshot-only"),
        "qwen 3B few-shot": lambda: load_generic(QWEN_8, "Qwen2.5-3B-Instruct|v2-fewshot|debias4"),
        "qwen 1.5B few-shot-only": lambda: load_generic(QWEN_8, "Qwen2.5-1.5B-Instruct|v2-fewshot-only|debias4"),
        "laya": lambda: load_generic("legacy8/laya_eval_results.json"),
    },
    "pre_registered": [
        ["strands few-shot", "jev zero-shot"],
        ["strands few-shot", "jev zero-shot", "kev few-shot-only"],
        ["strands few-shot", "jev zero-shot", "qwen 3B few-shot"],
        ["strands few-shot", "jev zero-shot", "kev few-shot-only", "qwen 3B few-shot"],
        ["jev zero-shot", "qwen 3B few-shot"],
        ["jev zero-shot", "kev few-shot-only", "qwen 3B few-shot"],
        ["strands few-shot", "strands zero-shot", "jev zero-shot", "kev few-shot-only",
         "qwen 3B few-shot", "qwen 1.5B few-shot-only"],
    ],
    "reference": ("strands few-shot", lambda: published("strands_v2_results.json", "strands-v2-fewshot")),
    "pre_note": "",
}

# 45-alarm councils were declared before any 45-alarm council was scored.
# Rule: keep the seven 8-alarm council shapes, and fill each family slot with
# that family's highest-scoring published variant on the 45 alarms (Strands
# zero-shot and few-shot are identical there, so the "second Strands" slot
# takes contrastive).  Three more are added by a mechanical rule: the top-3
# and top-4 single backends by published mean, and all eleven backends.
FULL_45 = {
    "tag": "_45_vs_jev",
    "backends": {
        "strands zero-shot": lambda: load_strands("strands_v2_results_45.json", "strands-v2-zeroshot"),
        "strands contrastive": lambda: load_strands("strands_v2_results_45.json", "strands-v2-contrastive"),
        "jev zero-shot": lambda: load_generic("jev_eval_results.json"),
        "kev zero-shot": lambda: load_generic("kev_eval_results.json", "kev-v2-zeroshot"),
        "qwen 3B zero-shot": lambda: load_generic(QWEN_45, "Qwen2.5-3B-Instruct|v2-zeroshot|debias4"),
        "qwen 1.5B few-shot-only": lambda: load_generic(QWEN_45, "Qwen2.5-1.5B-Instruct|v2-fewshot-only|debias4"),
        "laya": lambda: load_generic("laya_eval_results_45.json"),
        "bert": lambda: load_generic("bert_eval_laya_45.json", "benchmark"),
        "logreg": lambda: load_generic("classical_eval_logreg_45.json", "benchmark"),
        "gboost": lambda: load_generic("classical_eval_gboost_45.json", "benchmark"),
        "jevos zero-shot": lambda: load_generic("decision_eval_jevos_45.json", "benchmark"),
    },
    "pre_registered": [
        ["strands zero-shot", "jev zero-shot"],
        ["strands zero-shot", "jev zero-shot", "kev zero-shot"],
        ["strands zero-shot", "jev zero-shot", "qwen 3B zero-shot"],
        ["strands zero-shot", "jev zero-shot", "kev zero-shot", "qwen 3B zero-shot"],
        ["jev zero-shot", "qwen 3B zero-shot"],
        ["jev zero-shot", "kev zero-shot", "qwen 3B zero-shot"],
        ["strands zero-shot", "strands contrastive", "jev zero-shot", "kev zero-shot",
         "qwen 3B zero-shot", "qwen 1.5B few-shot-only"],
        ["jev zero-shot", "strands zero-shot", "bert"],
        ["jev zero-shot", "strands zero-shot", "bert", "logreg"],
        ["strands zero-shot", "strands contrastive", "jev zero-shot", "kev zero-shot",
         "qwen 3B zero-shot", "qwen 1.5B few-shot-only", "laya", "bert", "logreg", "gboost",
         "jevos zero-shot"],
    ],
    "reference": ("jev zero-shot", lambda: published("jev_eval_results.json")),
    "pre_note": (
        "Councils were declared before any 45-alarm council was scored: the seven 8-alarm shapes with each "
        "family slot filled by that family's best published variant on the 45 alarms (Strands zero-shot = "
        "few-shot there, so the second Strands slot is contrastive), plus the top-3 and top-4 singles by "
        "published mean and all eleven backends."
    ),
}


# --------------------------------------------------------------------------
# Council + statistics
# --------------------------------------------------------------------------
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
    """Exact two-sided paired sign-flip p-value over all 2^n sign patterns.

    Counted by an integer convolution (scores are stored to 4 dp), so it is
    exact and fast for n = 45 as well as n = 8.
    """
    ints = [round(d * SCALE) for d in diffs]
    obs = abs(sum(ints))
    dist = {0: 1}
    for v in ints:
        nxt: dict[int, int] = {}
        for s, c in dist.items():
            nxt[s + v] = nxt.get(s + v, 0) + c
            nxt[s - v] = nxt.get(s - v, 0) + c
        dist = nxt
    return sum(c for s, c in dist.items() if abs(s) >= obs) / 2 ** len(ints)


def boot_ci(diffs: list[float]) -> list[float]:
    """Paired-bootstrap 95% percentile CI of the mean difference (fixed seed)."""
    rng = random.Random(SEED)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return [round(means[int(0.025 * N_BOOT)], 4), round(means[int(0.975 * N_BOOT) - 1], 4)]


def configure(legacy: bool) -> None:
    global GROUND_TRUTHS, ALARMS
    ds = load_triage_dataset(legacy_only=True) if legacy else load_triage_dataset(split="test")
    GROUND_TRUTHS = ds["ground_truths"]
    ALARMS = list(GROUND_TRUTHS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="45-alarm test set instead of the legacy 8")
    args = ap.parse_args()
    cfg = FULL_45 if args.all else LEGACY
    configure(legacy=not args.all)
    n = len(ALARMS)
    backends = cfg["backends"]
    ref_name, ref_fn = cfg["reference"]

    data = {name: f() for name, f in backends.items()}
    ref = ref_fn()  # as published (its own P(yes) threshold)
    ref_mean = sum(ref) / n

    def row(names):
        per = council(data, names)
        scores = [per[a]["weighted_score"] for a in ALARMS]
        diffs = [s - r for s, r in zip(scores, ref)]
        return {
            "members": names,
            "score": round(sum(scores) / n, 4),
            "actions": int(sum(per[a]["fields"]["action"]["score"] for a in ALARMS)),
            "vs_reference_diff": round(sum(diffs) / n, 4),
            "vs_reference_ci95": boot_ci(diffs),
            "vs_reference_p": round(signflip(diffs), 4),
            "wins_ties_losses": [sum(d > 1e-9 for d in diffs), sum(abs(d) <= 1e-9 for d in diffs),
                                 sum(d < -1e-9 for d in diffs)],
            "per_alarm": dict(zip(ALARMS, scores)),
        }

    singles = [row([b]) for b in backends]
    pre = [row(c) for c in cfg["pre_registered"]]

    pool = [list(c) for r in range(2, 6) for c in itertools.combinations(backends, r)]
    cache = {tuple(c): council(data, c) for c in pool}
    loo, picks = [], []
    for held in ALARMS:
        train = [a for a in ALARMS if a != held]
        best = max(pool, key=lambda c: (sum(cache[tuple(c)][a]["weighted_score"] for a in train), -len(c)))
        picks.append(best)
        loo.append(cache[tuple(best)][held]["weighted_score"])
    loo_diffs = [s - r for s, r in zip(loo, ref)]
    loo_row = {
        "score": round(sum(loo) / n, 4),
        "vs_reference_diff": round(sum(loo_diffs) / n, 4),
        "vs_reference_ci95": boot_ci(loo_diffs),
        "vs_reference_p": round(signflip(loo_diffs), 4),
        "picked": [" + ".join(p) for p in picks],
    }
    in_sample = max(pool, key=lambda c: (sum(cache[tuple(c)][a]["weighted_score"] for a in ALARMS), -len(c)))
    in_sample_score = sum(cache[tuple(in_sample)][a]["weighted_score"] for a in ALARMS) / n

    out = {
        "n_alarms": n,
        "reference": ref_name,
        "reference_score_published": round(ref_mean, 4),
        "singles_yes_at_0.5": singles,
        "pre_registered": pre,
        "loo_selected": loo_row,
        "in_sample_best": {"members": in_sample, "score": round(in_sample_score, 4)},
    }
    (OUT_DIR / f"team_council{cfg['tag']}.json").write_text(json.dumps(out, indent=2))

    ref_label = ref_name[0].upper() + ref_name[1:]
    md = [
        "# Cross-team council" + (f" — {n}-alarm test set" if args.all else ""),
        "",
        "Post-hoc ensembles of the team's saved per-question probabilities (equal weights, P(yes) ≥ 0.5; "
        "Strands urgency is one-hot because its score head returns a scalar). "
        + (f"All {n} test alarms; few-shot examples come only from the separate few-shot pool. "
           if args.all else "Same 8 alarms as every backend. ")
        + f"Reference: {ref_label} as published = **{ref_mean:.3f}**. "
        f"p = exact paired sign-flip test vs that reference (n = {n}); CI = paired-bootstrap 95% CI of Δ.",
        "",
        "## Pre-registered councils",
        "",
    ]
    if cfg["pre_note"]:
        md += [cfg["pre_note"], ""]
    md += [
        f"| Council | Score | Actions | Δ vs {ref_label} | 95% CI | p | W/T/L |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in pre:
        w, t, l = r["wins_ties_losses"]
        lo, hi = r["vs_reference_ci95"]
        md.append(f"| {' + '.join(r['members'])} | **{r['score']:.3f}** | {r['actions']}/{n} | "
                  f"{r['vs_reference_diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {r['vs_reference_p']:.3f} | {w}/{t}/{l} |")
    lo, hi = loo_row["vs_reference_ci95"]
    md += [
        "",
        f"**Leave-one-out selected council** (chosen on {n - 1} alarms, scored on the held-out one, over all "
        f"{len(pool)} combinations of 2–5 backends): **{loo_row['score']:.3f}** "
        f"(Δ {loo_row['vs_reference_diff']:+.3f}, CI [{lo:+.3f}, {hi:+.3f}], p = {loo_row['vs_reference_p']:.3f}). "
        f"The in-sample best combination ({' + '.join(in_sample)}) scores {in_sample_score:.3f}; "
        "the gap to the LOO score is the optimism from picking on the test alarms.",
        "",
        "## Single backends re-scored under the same rule (P(yes) ≥ 0.5)",
        "",
        "| Backend | Score | Actions |",
        "|---|---|---|",
    ]
    for r in singles:
        md.append(f"| {r['members'][0]} | {r['score']:.3f} | {r['actions']}/{n} |")
    if args.all:
        md += ["", "Strands, Jev and Kev were published with P(yes) ≥ 0.3, so their single scores here can differ "
               "from their own results files."]
    else:
        md += ["", "Strands and Kev were published with P(yes) ≥ 0.3, which is why their single scores here "
               "are lower (0.845, 0.673) than in their own results files (0.858, 0.748)."]
    (OUT_DIR / f"team_council{cfg['tag']}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
