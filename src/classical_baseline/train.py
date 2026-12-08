"""Train classical baselines: one model per triage question.

    uv run python -m classical_baseline.train --model logreg
    uv run python -m classical_baseline.train --model gboost

Uses the same synthetic train/val split as the plain ModernBERT baseline
(``data/bert_baseline``, generated if missing with the same seed), so the
models are directly comparable.  CPU only; takes seconds to a few minutes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from bert_baseline.data import read_jsonl, write_splits
from classical_baseline import HEADS, MODEL_KINDS
from classical_baseline.features import featurize


def make_estimator(kind: str, seed: int):
    if kind == "logreg":
        return LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    if kind == "gboost":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                              random_state=seed)
    raise ValueError(f"unknown model kind {kind!r}; expected {MODEL_KINDS}")


def _matrix(vec: DictVectorizer, feats, kind: str):
    x = vec.transform(feats)
    return x.toarray() if kind == "gboost" else x  # HistGradientBoosting needs dense input


def train(kind: str, data_dir: str = "data/bert_baseline", n_alarms: int = 5000, seed: int = 42,
          out: str | None = None) -> str:
    data = Path(data_dir)
    if not (data / "train.jsonl").exists():
        print(f"Generating {n_alarms} synthetic alarms into {data} ...", flush=True)
        print(write_splits(str(data), n_alarms, seed), flush=True)
    train_rows = read_jsonl(data / "train.jsonl")
    val_rows = read_jsonl(data / "val.jsonl")

    vec = DictVectorizer(sparse=True)
    vec.fit([featurize(r["context"]) for r in train_rows])
    x_train = _matrix(vec, [featurize(r["context"]) for r in train_rows], kind)
    x_val = _matrix(vec, [featurize(r["context"]) for r in val_rows], kind)

    models, classes, val_acc = {}, {}, {}
    t0 = time.time()
    for h in HEADS:
        y = np.array([r["labels"][h] for r in train_rows])
        est = make_estimator(kind, seed)
        est.fit(x_train, y)
        models[h] = est
        classes[h] = [str(c) for c in est.classes_]
        y_val = np.array([r["labels"][h] for r in val_rows])
        val_acc[h] = round(float((est.predict(x_val) == y_val).mean()), 4)
        print(f"  {h:<16} classes={len(classes[h]):<3} val_acc={val_acc[h]}", flush=True)
    train_time = time.time() - t0

    out_dir = Path(out or f"checkpoints/classical/{kind}")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": kind, "n_train": len(train_rows), "n_val": len(val_rows),
        "n_features": len(vec.feature_names_), "val_accuracy": val_acc,
        "train_time_s": round(train_time, 2), "seed": seed,
    }
    joblib.dump({"vectorizer": vec, "models": models, "classes": classes, "kind": kind, "meta": meta},
                out_dir / "model.joblib")
    (out_dir / "training_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {kind} ({len(vec.feature_names_)} features, {train_time:.1f}s) to {out_dir}")
    return str(out_dir)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODEL_KINDS + ["both"], default="both")
    ap.add_argument("--data-dir", default="data/bert_baseline")
    ap.add_argument("--n-alarms", type=int, default=5000, help="used only if the data dir is empty")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    for kind in (MODEL_KINDS if args.model == "both" else [args.model]):
        print(f"== training {kind}")
        train(kind, args.data_dir, args.n_alarms, args.seed)


if __name__ == "__main__":
    main()
