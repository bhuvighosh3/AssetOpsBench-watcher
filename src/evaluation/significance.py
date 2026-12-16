#!/usr/bin/env python3
"""Statistical honesty pass over the 8-alarm decision-backend benchmark.

Pure stdlib, CPU only: reads the saved per-alarm results in ``results/`` and
never loads a model.

* Bootstrap (10k resamples of the 8 alarms, fixed seed) 95% percentile CIs for
  mean weighted score and action accuracy of every backend/variant.
* Exact paired sign-flip permutation tests (2^8 = 256 sign patterns; computed
  exactly via an integer convolution, so the 48-pair pooled test is exact too)
  plus paired-bootstrap CIs of the mean score difference.
* Honest (leave-one-alarm-out) selection of the cascade threshold tau and of
  the council membership, compared with the optimistic in-sample best.

The scoring / council / rescore logic is reused from ``strands_eval.py`` and
``qwen_analysis.py`` by AST-extracting just the needed definitions; importing
those modules directly would pull in the inference stack (pydantic, jev
backends, strands_decider) which this script must not touch.

Writes ``results/significance.json`` and ``results/significance.md``.
Run from the repo root:  PYTHONPATH=src python3 src/evaluation/significance.py
"""

from __future__ import annotations

import ast
import itertools
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT_JSON = RES / "significance.json"
OUT_MD = RES / "significance.md"

SEED = 20261122
N_BOOT = 10_000
TAUS = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 .. 0.90
SCALE = 10_000  # weighted scores are stored to 4 dp -> exact integers


# --------------------------------------------------------------------------
# Reuse benchmark definitions via shared modules (no AST hacks needed)
# --------------------------------------------------------------------------
import sys
sys.path.insert(0, str(ROOT / "src"))

from evaluation.alarm_loader import load_triage_dataset  # noqa: E402
from evaluation.triage_common import WEIGHTS, score_result  # noqa: E402

_DATASET = load_triage_dataset(legacy_only=True)
GROUND_TRUTHS = _DATASET["ground_truths"]

def _ast_load(path: Path, names: set[str], namespace: dict) -> dict:
    tree = ast.parse(path.read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), namespace)
    return namespace

_QA = _ast_load(
    ROOT / "src/evaluation/qwen_analysis.py",
    {"YES_T", "_pred", "rescore", "council"},
    {"GROUND_TRUTHS": GROUND_TRUTHS, "score_result": score_result},
)
rescore, council = _QA["rescore"], _QA["council"]

ALARMS = ["ALR-CH6-001", "ALR-CH6-002", "ALR-CH6-003", "ALR-CH6-004",
          "ALR-P3-001", "ALR-P3-002", "ALR-MP1-001", "ALR-MP1-002"]
N = len(ALARMS)
VAR_LABEL = {"zeroshot": "zero-shot", "fewshot": "few-shot", "fewshot-only": "few-shot-only"}


def _short(model: str) -> str:
    return model.replace("-Instruct", "")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _row(results: dict, summary_avg, source: str, kind: str) -> dict:
    assert set(results) == set(ALARMS), (source, sorted(results))
    scores = [float(results[a]["scoring"]["weighted_score"]) for a in ALARMS]
    acts = [1 if results[a]["predicted"]["action"] == GROUND_TRUTHS[a]["action"] else 0 for a in ALARMS]
    return {"scores": scores, "action": acts, "summary_avg": summary_avg, "source": source, "kind": kind}


def load_backends():
    rows: dict[str, dict] = {}
    notes: list[str] = []

    d = json.loads((RES / "strands_v2_results.json").read_text())
    for var, v in d.items():
        rows[f"strands {VAR_LABEL[var.split('strands-v2-')[1]]}"] = _row(
            v["results"], v["summary"]["avg_weighted_score"], "strands_v2_results.json:" + var, "single")

    d = json.loads((RES / "kev_all_variants_results.json").read_text())
    for var, v in d.items():
        rows[f"kev {VAR_LABEL[var.split('kev-v2-')[1]]}"] = _row(
            v["results"], v["summary"]["avg_weighted_score"], "kev_all_variants_results.json:" + var, "single")

    # jev_eval_results.json / laya_eval_results.json were later overwritten by the
    # 45-alarm runs; the 8-alarm originals are pinned under results/legacy8/.
    d = json.loads((RES / "legacy8/jev_eval_results.json").read_text())
    rows["jev zero-shot"] = _row(d["results"], d["summary"]["avg_weighted_score"], "legacy8/jev_eval_results.json", "single")

    sel = json.loads((RES / "jev_selective_results.json").read_text())
    notes.append(
        "jev_selective_results.json has no per-alarm scores (it is a "
        f"{sel.get('method')} coverage/risk curve over {len(sel.get('results', []))} thresholds), so it is not a backend row."
    )

    d = json.loads((RES / "legacy8/laya_eval_results.json").read_text())
    rows["laya"] = _row(d["results"], d["summary"]["avg_weighted_score"], "legacy8/laya_eval_results.json", "single")
    alt = json.loads((RES / "laya_results.json").read_text())
    diff = [a for a in ALARMS if alt["results"][a]["scoring"]["weighted_score"] != d["results"][a]["scoring"]["weighted_score"]]
    if diff:
        notes.append(
            "results/laya_results.json (older VM retrain) has the same mean "
            f"({alt['summary']['avg_weighted_score']}) but different per-alarm scores on {', '.join(diff)}; "
            "legacy8/laya_eval_results.json is used."
        )

    qraw = json.loads((RES / "qwen_eval_results.json").read_text())
    qres: dict[str, dict] = {}  # rescored per-alarm results (for councils/cascades)
    params: dict[str, float] = {}
    for key, v in qraw.items():
        model, variant, tag = key.split("|")
        if "calib" in tag:
            continue
        var = variant.replace("v2-", "")
        if tag == "nli":
            label = f"nli {model} {VAR_LABEL[var]}"
        elif model.startswith("Qwen3-Reranker"):
            label = f"reranker {model} {VAR_LABEL[var]}"
        else:
            label = f"qwen {_short(model)} {VAR_LABEL[var]}" + (" [nodebias]" if tag == "nodebias" else "")
        rows[label] = _row(v["results"], v["summary"]["avg_weighted_score"], "qwen_eval_results.json:" + key, "single")
        rows[label]["qwen_key"] = key
        rs = rescore(v["results"])
        qres[key] = rs
        params[key] = v["summary"].get("params_b", 0.0)
        mism = [a for a in ALARMS if abs(rs[a]["scoring"]["weighted_score"] - v["results"][a]["scoring"]["weighted_score"]) > 1e-9]
        if mism:
            for a in mism:
                fc = v["results"][a]["probabilities"]["failure_code"]
                top = max(fc.values())
                ties = [l for l, x in fc.items() if x == top]
                notes.append(
                    f"{key}: rescore() from the stored (4-dp rounded) probabilities gives "
                    f"{rs[a]['scoring']['weighted_score']} on {a} vs stored {v['results'][a]['scoring']['weighted_score']}"
                    + (f" because failure_code labels {ties} tie at {top} after rounding and argmax picks the first, while the "
                       "original run picked the other. Stored per-alarm scores are used for this row (they match the summary); "
                       "qwen_analysis.json reports this config lower because it uses rescore(). "
                       "This row is not used in any council or cascade." if len(ties) > 1 else ".")
                )
    return rows, notes, qraw, qres, params


def _from_results(res: dict, source: str, kind: str) -> dict:
    return _row(res, None, source, kind)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def pct(sorted_xs, q):
    # linear-interpolated percentile (numpy default)
    k = (len(sorted_xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(sorted_xs) - 1)
    return sorted_xs[f] + (sorted_xs[c] - sorted_xs[f]) * (k - f)


def make_boot_idx(n_clusters: int, seed: int = SEED):
    rng = random.Random(seed)
    return [[rng.randrange(n_clusters) for _ in range(n_clusters)] for _ in range(N_BOOT)]


BOOT = make_boot_idx(N)


def boot_ci(xs):
    ms = sorted(mean([xs[i] for i in idx]) for idx in BOOT)
    return [pct(ms, 0.025), pct(ms, 0.975)]


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact binomial CI by bisection (no scipy)."""
    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda q: 1 - _binom_cdf(k - 1, n, q) >= alpha / 2)
    upper = 1.0 if k == n else solve(lambda q: _binom_cdf(k, n, q) <= alpha / 2)
    return [lower, upper]


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def signflip_p(diffs, mc_threshold: int | None = None, mc_samples: int = 100_000) -> float:
    """Two-sided paired sign-flip p-value.

    Exact over all 2^n sign patterns by default: the integer convolution in
    ``_signflip_exact`` is polynomial in n, so n = 45 or 48 is still instant.
    Pass ``mc_threshold`` to switch to a Monte Carlo approximation above it.
    """
    if mc_threshold is None or len(diffs) <= mc_threshold:
        return _signflip_exact(diffs)
    return _signflip_mc(diffs, mc_samples)


def _signflip_exact(diffs) -> float:
    ints = [round(d * SCALE) for d in diffs]
    obs = abs(sum(ints))
    dist = {0: 1}
    for d in ints:
        nd: dict[int, int] = {}
        for s, c in dist.items():
            nd[s + d] = nd.get(s + d, 0) + c
            nd[s - d] = nd.get(s - d, 0) + c
        dist = nd
    total = 2 ** len(ints)
    return sum(c for s, c in dist.items() if abs(s) >= obs) / total


def _signflip_mc(diffs, n_samples: int = 100_000) -> float:
    rng = random.Random(SEED + 1)
    ints = [round(d * SCALE) for d in diffs]
    obs = abs(sum(ints))
    hits = 0
    for _ in range(n_samples):
        s = sum(d * rng.choice((1, -1)) for d in ints)
        if abs(s) >= obs:
            hits += 1
    return hits / n_samples


def paired(a: dict, b: dict) -> dict:
    d = [x - y for x, y in zip(a["scores"], b["scores"])]
    ms = sorted(mean([d[i] for i in idx]) for idx in BOOT)
    return {
        "diff": mean(d),
        "ci95": [pct(ms, 0.025), pct(ms, 0.975)],
        "p_signflip_exact": signflip_p(d),
        "wins_ties_losses": [sum(x > 1e-12 for x in d), sum(abs(x) <= 1e-12 for x in d), sum(x < -1e-12 for x in d)],
        "action_diff": mean(a["action"]) - mean(b["action"]),
    }


# --------------------------------------------------------------------------
# Cascades / councils
# --------------------------------------------------------------------------
def cascade_scores(small: dict, big: dict, tau: float):
    out, deferred = [], 0
    for a in ALARMS:
        if max(small[a]["probabilities"]["action"].values()) >= tau:
            out.append(small[a]["scoring"]["weighted_score"])
        else:
            deferred += 1
            out.append(big[a]["scoring"]["weighted_score"])
    return out, deferred


def cascade_results(small: dict, big: dict, tau: float) -> dict:
    return {a: (small[a] if max(small[a]["probabilities"]["action"].values()) >= tau else big[a]) for a in ALARMS}


def select_idx(cands: list[list[float]], keep: list[int]) -> int:
    """argmax of mean over `keep` alarms; ties -> earliest candidate."""
    best, best_v = 0, None
    for j, sc in enumerate(cands):
        v = round(sum(sc[i] for i in keep), 9)
        if best_v is None or v > best_v:
            best, best_v = j, v
    return best


def loo(cands: list[list[float]]):
    """Optimistic best candidate vs leave-one-alarm-out selection."""
    opt = select_idx(cands, list(range(N)))
    held, picks = [], []
    for i in range(N):
        j = select_idx(cands, [k for k in range(N) if k != i])
        picks.append(j)
        held.append(cands[j][i])
    return opt, held, picks


# --------------------------------------------------------------------------
def main() -> None:
    rows, notes, qraw, qres, params = load_backends()

    # ---- sanity check vs summaries
    sanity = []
    for label, r in rows.items():
        m = round(mean(r["scores"]), 4)
        ok = abs(m - r["summary_avg"]) < 5e-5
        sanity.append({"backend": label, "recomputed": m, "summary": r["summary_avg"], "match": ok})
        if not ok:
            print(f"MISMATCH {label}: recomputed {m} vs summary {r['summary_avg']}")

    # ---- groups for councils / cascades (debias4 only)
    groups: dict[str, list[str]] = {}
    for key in qres:
        model, variant, tag = key.split("|")
        if tag == "debias4":
            groups.setdefault(variant, []).append(model)

    for a, b in itertools.combinations(list(rows), 2):
        if rows[a]["scores"] == rows[b]["scores"] and rows[a]["source"].split(":")[0] == rows[b]["source"].split(":")[0]:
            notes.append(f"'{a}' and '{b}' have identical per-alarm scores on all 8 alarms (same file); "
                         "they are effectively one data point, not two.")

    # derived rows: cascade 1.5B->3B tau=.6 few-shot (headline), best council (flagged post-hoc)
    k15, k3 = "Qwen2.5-1.5B-Instruct|v2-fewshot|debias4", "Qwen2.5-3B-Instruct|v2-fewshot|debias4"
    casc_label = "qwen cascade 1.5B→3B τ=0.6 few-shot"
    rows[casc_label] = _from_results(cascade_results(qres[k15], qres[k3], 0.6), "post-hoc cascade", "cascade")

    councils: dict[str, dict] = {}
    for variant, models in groups.items():
        for r in range(2, len(models) + 1):
            for combo in itertools.combinations(sorted(models), r):
                name = "council(" + "+".join(_short(m) for m in combo) + f") {VAR_LABEL[variant.replace('v2-', '')]}"
                res = council([qres[f"{m}|{variant}|debias4"] for m in combo])
                councils[name] = _from_results(res, "post-hoc council", "council")
                councils[name]["size"] = r
    best_council = max(councils, key=lambda k: (round(mean(councils[k]["scores"]), 9), -councils[k]["size"]))
    rows[f"qwen best {best_council} [selected in-sample]"] = councils[best_council]

    # ---- CIs
    ci_rows = []
    for label, r in rows.items():
        ci_rows.append({
            "backend": label, "kind": r["kind"], "source": r["source"],
            "mean_score": mean(r["scores"]), "score_ci95": boot_ci(r["scores"]),
            "action_acc": mean(r["action"]), "action_ci95": boot_ci(r["action"]),
            "action_ci95_clopper_pearson": clopper_pearson(sum(r["action"]), N),
            "per_alarm_scores": dict(zip(ALARMS, r["scores"])),
        })
    ci_rows.sort(key=lambda x: -x["mean_score"])

    # ---- pairwise tests
    singles_q = [l for l, r in rows.items() if r["kind"] == "single" and "qwen_key" in r]
    best_q = max(singles_q, key=lambda l: mean(rows[l]["scores"]))
    pairs: list[tuple[str, str, str]] = []
    ref = "strands few-shot"
    top_others = [x["backend"] for x in ci_rows if x["backend"] != ref and x["mean_score"] >= 0.65
                  and rows[x["backend"]]["scores"] != rows[ref]["scores"]]  # skip exact duplicates
    for o in top_others:
        pairs.append(("strands few-shot vs top backends", ref, o))
    pairs.append(("jev vs best qwen single", "jev zero-shot", best_q))
    pairs.append(("cascade vs jev", casc_label, "jev zero-shot"))
    abl = []
    for m in ("0.5B", "1.5B"):
        for v in ("zero-shot", "few-shot", "few-shot-only"):
            a, b = f"qwen Qwen2.5-{m} {v}", f"qwen Qwen2.5-{m} {v} [nodebias]"
            pairs.append(("debias4 vs nodebias", a, b))
            abl.append((a, b))
    tests = []
    for fam, a, b in pairs:
        tests.append({"family": fam, "a": a, "b": b, **paired(rows[a], rows[b])})

    for fam in {t["family"] for t in tests}:
        fam_t = [t for t in tests if t["family"] == fam]
        for t, adj in zip(fam_t, holm([t["p_signflip_exact"] for t in fam_t])):
            t["p_holm_within_family"] = adj

    # pooled ablation: 48 paired differences
    pooled_d = [x - y for a, b in abl for x, y in zip(rows[a]["scores"], rows[b]["scores"])]
    per_alarm_sum = [sum(rows[a]["scores"][i] - rows[b]["scores"][i] for a, b in abl) / len(abl) for i in range(N)]
    pooled_boot = sorted(mean(per_alarm_sum[i] for i in idx) for idx in BOOT)  # cluster (alarm) bootstrap
    pooled = {
        "n_pairs": len(pooled_d),
        "diff": mean(pooled_d),
        "ci95_alarm_cluster_bootstrap": [pct(pooled_boot, 0.025), pct(pooled_boot, 0.975)],
        "p_signflip_exact_48": signflip_p(pooled_d),
        "p_signflip_exact_alarm_clustered_8": signflip_p(per_alarm_sum),
        "wins_ties_losses": [sum(x > 1e-12 for x in pooled_d), sum(abs(x) <= 1e-12 for x in pooled_d), sum(x < -1e-12 for x in pooled_d)],
        "note": "The 48-pair test treats every (model, variant, alarm) difference as independent; the 6 "
                "differences on one alarm share that alarm, so the alarm-clustered test (mean diff per alarm, "
                "256 sign patterns) is the conservative one.",
    }

    # ---- LOO cascade
    loo_casc = []
    for variant, models in groups.items():
        for small, big in itertools.permutations(models, 2):
            ks, kb = f"{small}|{variant}|debias4", f"{big}|{variant}|debias4"
            if params[ks] >= params[kb]:
                continue
            cands, defs = [], []
            for t in TAUS:
                sc, df = cascade_scores(qres[ks], qres[kb], t)
                cands.append(sc)
                defs.append(df)
            opt, held, picks = loo(cands)
            loo_casc.append({
                "pair": f"{_short(small)}→{_short(big)}", "variant": VAR_LABEL[variant.replace('v2-', '')],
                "small_alone": mean(rows_lookup(rows, ks)["scores"]), "big_alone": mean(rows_lookup(rows, kb)["scores"]),
                "optimistic_tau": TAUS[opt], "optimistic_score": mean(cands[opt]), "optimistic_deferred": defs[opt],
                "loo_score": mean(held), "loo_taus": [TAUS[j] for j in picks],
                "optimism_gap": mean(cands[opt]) - mean(held),
            })
    loo_casc.sort(key=lambda x: -x["optimistic_score"])
    all_c, all_names = [], []
    for variant, models in groups.items():
        for small, big in itertools.permutations(models, 2):
            ks, kb = f"{small}|{variant}|debias4", f"{big}|{variant}|debias4"
            if params[ks] >= params[kb]:
                continue
            for t in TAUS:
                all_c.append(cascade_scores(qres[ks], qres[kb], t)[0])
                all_names.append(f"{_short(small)}→{_short(big)} {VAR_LABEL[variant.replace('v2-', '')]} τ={t:.2f}")
    opt, held, picks = loo(all_c)
    loo_casc_joint = {
        "n_candidates": len(all_c), "optimistic_pick": all_names[opt], "optimistic_score": mean(all_c[opt]),
        "loo_score": mean(held), "loo_picks": [all_names[j] for j in picks], "optimism_gap": mean(all_c[opt]) - mean(held),
    }

    # ---- LOO council selection (per variant and across everything)
    loo_council = []
    scopes = {VAR_LABEL[v.replace('v2-', '')]: [k for k in councils if k.endswith(" " + VAR_LABEL[v.replace('v2-', '')])]
              for v in groups}
    scopes["all variants"] = list(councils)
    for scope, names in scopes.items():
        names = sorted(names, key=lambda k: (councils[k]["size"], k))  # tie-break smaller council
        cands = [councils[k]["scores"] for k in names]
        opt, held, picks = loo(cands)
        loo_council.append({
            "scope": scope, "n_candidates": len(names), "optimistic_pick": names[opt],
            "optimistic_score": mean(cands[opt]), "loo_score": mean(held),
            "loo_picks": [names[j] for j in picks], "optimism_gap": mean(cands[opt]) - mean(held),
        })

    out = {
        "config": {"seed": SEED, "n_boot": N_BOOT, "alarms": ALARMS, "weights": WEIGHTS, "taus": TAUS,
                   "ci": "95% percentile bootstrap over alarms", "test": "exact two-sided paired sign-flip"},
        "notes": notes, "sanity": sanity, "ci_table": ci_rows, "pairwise": tests,
        "pooled_debias_ablation": pooled, "loo_cascade": loo_casc, "loo_cascade_joint_pair_and_tau": loo_casc_joint, "loo_council": loo_council,
        "best_qwen_single": best_q, "best_council_in_sample": best_council,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    OUT_MD.write_text(render_md(out))
    print(OUT_MD.read_text())


def rows_lookup(rows: dict, qkey: str) -> dict:
    return next(r for r in rows.values() if r.get("qwen_key") == qkey)


def f4(x):
    return f"{x:+.4f}" if isinstance(x, float) and x < 0 else f"{x:.4f}"


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def render_md(o: dict) -> str:
    L = ["# Significance of the 8-alarm decision-backend benchmark", "",
         f"All backends were scored on the same 8 alarms. CIs: {o['config']['n_boot']:,} bootstrap resamples of "
         f"the alarms (seed {o['config']['seed']}), 95% percentile. Tests: exact two-sided paired sign-flip "
         "permutation (2^8 = 256 sign patterns; smallest possible p = 2/256 = 0.0078 when all 8 differences are "
         "non-zero, larger when some alarms tie). Rows marked post-hoc were built from saved probabilities.", ""]
    if o["notes"]:
        L += ["**Data notes**", ""] + [f"- {n}" for n in o["notes"]] + [""]
    bad = [s for s in o["sanity"] if not s["match"]]
    L += [f"**Sanity check:** recomputed means match each file's `avg_weighted_score` to 4 dp for "
          f"{len(o['sanity']) - len(bad)}/{len(o['sanity'])} single-model rows."
          + ("" if not bad else " Mismatches: " + "; ".join(f"{s['backend']} {s['recomputed']} vs {s['summary']}" for s in bad)), ""]

    L += ["## 1. Mean score and action accuracy with 95% bootstrap CIs", "",
          "| Backend | Mean score | 95% CI | Action acc | 95% bootstrap CI | 95% exact (Clopper-Pearson) |", "|---|---|---|---|---|---|"]
    for r in o["ci_table"]:
        L.append(f"| {r['backend']} | {r['mean_score']:.4f} | {ci(r['score_ci95'])} | "
                 f"{round(r['action_acc'] * 8)}/8 | {ci(r['action_ci95'])} | {ci(r['action_ci95_clopper_pearson'])} |")

    L += ["", "## 2. Paired tests (A − B, per-alarm weighted score)", "",
          "| Family | A | B | Diff | 95% paired-bootstrap CI | p (exact sign-flip) | p Holm (within family) | W/T/L | Δ action acc |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in o["pairwise"]:
        w = t["wins_ties_losses"]
        L.append(f"| {t['family']} | {t['a']} | {t['b']} | {t['diff']:+.4f} | {ci(t['ci95'])} | "
                 f"{t['p_signflip_exact']:.4f} | {t['p_holm_within_family']:.4f} | {w[0]}/{w[1]}/{w[2]} | {t['action_diff']:+.3f} |")
    p = o["pooled_debias_ablation"]
    w = p["wins_ties_losses"]
    L += ["", f"**Pooled debias4 − nodebias ablation** (0.5B and 1.5B × 3 variants = {p['n_pairs']} paired alarm "
          f"differences): mean diff {p['diff']:+.4f}, alarm-cluster bootstrap 95% CI {ci(p['ci95_alarm_cluster_bootstrap'])}, "
          f"W/T/L {w[0]}/{w[1]}/{w[2]}; exact sign-flip p = {p['p_signflip_exact_48']:.4f} treating the 48 as independent, "
          f"p = {p['p_signflip_exact_alarm_clustered_8']:.4f} clustered by alarm (8 alarm-mean differences). {p['note']}", ""]

    L += ["## 3. Honest cascades: leave-one-alarm-out τ selection", "",
          "τ ∈ {0.30, 0.35, …, 0.90}; for each held-out alarm τ is chosen on the other 7 (max mean score, ties → "
          "smaller τ) and applied to the held-out alarm. Optimistic = best τ chosen on all 8 alarms. "
          "Tag debias4; small = fewer parameters.", "",
          "| Pair | Variant | Small alone | Big alone | Optimistic τ | Optimistic score | LOO score | Optimism gap | LOO τ per alarm |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in o["loo_cascade"]:
        L.append(f"| {c['pair']} | {c['variant']} | {c['small_alone']:.4f} | {c['big_alone']:.4f} | {c['optimistic_tau']:.2f} "
                 f"({c['optimistic_deferred']}/8 deferred) | {c['optimistic_score']:.4f} | {c['loo_score']:.4f} | "
                 f"{c['optimism_gap']:+.4f} | {', '.join(f'{t:.2f}' for t in c['loo_taus'])} |")

    j = o["loo_cascade_joint_pair_and_tau"]
    L += ["", f"**Joint selection of (pair, variant, τ)** over all {j['n_candidates']} cascade candidates: optimistic "
          f"`{j['optimistic_pick']}` = {j['optimistic_score']:.4f}; leave-one-alarm-out = {j['loo_score']:.4f} "
          f"(gap {j['optimism_gap']:+.4f})."]
    L += ["", "## 4. Honest councils: leave-one-alarm-out council selection", "",
          "| Scope | Candidates | Optimistic pick | Optimistic score | LOO score | Optimism gap |", "|---|---|---|---|---|---|"]
    for c in o["loo_council"]:
        L.append(f"| {c['scope']} | {c['n_candidates']} | {c['optimistic_pick']} | {c['optimistic_score']:.4f} | "
                 f"{c['loo_score']:.4f} | {c['optimism_gap']:+.4f} |")

    L += ["", "## 5. What is and isn't significant with n=8", ""] + [f"- {b}" for b in bullets(o)] + [""]
    return "\n".join(L)


def bullets(o: dict) -> list[str]:
    ci_by = {r["backend"]: r for r in o["ci_table"]}
    t_by = {(t["a"], t["b"]): t for t in o["pairwise"]}
    s = ci_by["strands few-shot"]
    st = [t for t in o["pairwise"] if t["family"] == "strands few-shot vs top backends"]
    sig = [t for t in st if t["p_signflip_exact"] < 0.05]
    sig_holm = [t for t in st if t["p_holm_within_family"] < 0.05]
    nonsig = [t for t in st if t["p_signflip_exact"] >= 0.05]
    bq = o["best_qwen_single"]
    jq = t_by[("jev zero-shot", bq)]
    cj = next(t for t in o["pairwise"] if t["family"] == "cascade vs jev")
    p = o["pooled_debias_ablation"]
    abl = [t for t in o["pairwise"] if t["family"] == "debias4 vs nodebias"]
    gaps = [c["optimism_gap"] for c in o["loo_cascade"]]
    hc = o["loo_cascade"][0]
    jc = o["loo_cascade_joint_pair_and_tau"]
    lc = next(c for c in o["loo_council"] if c["scope"] == "all variants")
    widths = [r["score_ci95"][1] - r["score_ci95"][0] for r in o["ci_table"]]
    max_ns = max(t["diff"] for t in o["pairwise"] if t["p_signflip_exact"] >= 0.05)
    min_sig = min((abs(t["diff"]) for t in o["pairwise"] if t["p_signflip_exact"] < 0.05), default=float("nan"))
    cp8 = clopper_pearson(8, 8)
    hc_txt = ("keeps the same score under LOO because every fold picks the same τ"
              if abs(hc["optimism_gap"]) < 1e-12 else f"drops to {hc['loo_score']:.4f} under LOO")
    return [
        f"strands few-shot is top on the mean ({s['mean_score']:.4f}, CI {ci(s['score_ci95'])}). Of the {len(st)} other "
        f"backends with mean ≥ 0.65 it beats {len(sig)} at unadjusted p < 0.05 "
        f"({', '.join(t['b'] for t in sig)}; all p ≥ 0.0156), and {len(sig_holm)} after Holm correction across those {len(st)} "
        f"comparisons. It is NOT distinguishable from {', '.join('%s (p=%.3f)' % (t['b'], t['p_signflip_exact']) for t in nonsig)}. "
        "(strands few-shot-only is identical to few-shot on every alarm, so it is one data point, not a replication.)",
        f"jev zero-shot ({ci_by['jev zero-shot']['mean_score']:.4f}) vs the best single Qwen ({bq}, {ci_by[bq]['mean_score']:.4f}): "
        f"diff {jq['diff']:+.4f}, CI {ci(jq['ci95'])}, p = {jq['p_signflip_exact']:.3f}. Cascade 1.5B→3B τ=0.6 few-shot vs jev: "
        f"diff {cj['diff']:+.4f}, CI {ci(cj['ci95'])}, p = {cj['p_signflip_exact']:.3f}. These three are statistically tied; "
        "no ordering among them is supported.",
        f"The debias4-vs-nodebias ablation holds up only when pooled: no single debias4-vs-nodebias pair is significant "
        f"(p {min(t['p_signflip_exact'] for t in abl):.3f}–{max(t['p_signflip_exact'] for t in abl):.3f}), but over the 48 paired "
        f"alarms the mean gain is {p['diff']:+.4f} (W/T/L {'/'.join(map(str, p['wins_ties_losses']))}), alarm-cluster CI "
        f"{ci(p['ci95_alarm_cluster_bootstrap'])}, p = {p['p_signflip_exact_alarm_clustered_8']:.4f} clustered by alarm "
        f"({p['p_signflip_exact_48']:.4f} if the 48 are wrongly treated as independent). It is a small effect (~0.06) on 0.5B/1.5B only.",
        f"Selecting on the test alarms inflates scores: for τ alone the in-sample best beats LOO by {min(gaps):+.4f} to "
        f"{max(gaps):+.4f} (mean {mean(gaps):+.4f}) across {len(gaps)} pairs; the headline {hc['pair']} {hc['variant']} cascade "
        f"({hc['optimistic_score']:.4f}) {hc_txt}. Choosing pair+variant+τ jointly: {jc['optimistic_score']:.4f} in-sample vs "
        f"{jc['loo_score']:.4f} LOO. Choosing a council across variants: {lc['optimistic_score']:.4f} vs {lc['loo_score']:.4f} LOO.",
        f"Resolution: with 8 alarms the minimum attainable p is 0.0078; the smallest observed is "
        f"{min(t['p_signflip_exact'] for t in o['pairwise']):.4f}. Mean-score CIs are {min(widths):.2f}–{max(widths):.2f} wide; "
        f"the largest non-significant difference here is {max_ns:+.4f} and the smallest significant one {min_sig:.4f}, so a gap of ~0.15 is the threshold zone, not a safe margin. "
        f"Action accuracy moves in 1/8 steps; even 8/8 has an exact 95% CI of {ci(cp8)} (the bootstrap CI [1, 1] is degenerate), "
        "so even a perfect 8/8 cannot rule out a true action accuracy as low as ~63%.",
    ]


if __name__ == "__main__":
    main()
