"""CLI for Laya: datagen, train, eval, calibrate."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_datagen(args: argparse.Namespace) -> None:
    from laya.datagen.assemble import assemble_dataset

    counts = assemble_dataset(
        output_dir=args.output,
        n_synthetic=args.n_synthetic,
        seed=args.seed,
    )
    print(f"Dataset assembled: {counts}")


def _cmd_train(args: argparse.Namespace) -> None:
    from laya.train import train

    best_path = train(config_path=args.config, resume_from=args.resume, start_epoch=args.start_epoch)
    print(f"Best checkpoint saved to: {best_path}")


def _cmd_eval(args: argparse.Namespace) -> None:
    from laya.evaluate import evaluate

    metrics = evaluate(
        checkpoint_path=args.checkpoint,
        test_path=args.test_data,
    )
    print(json.dumps(metrics, indent=2))


def _cmd_export(args: argparse.Namespace) -> None:
    from laya.export_onnx import export_onnx

    export_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
    )


def _cmd_calibrate(args: argparse.Namespace) -> None:
    from laya.calibrate import calibrate

    temps = calibrate(
        checkpoint_path=args.checkpoint,
        val_path=args.val_data,
    )
    print(f"Calibration temperatures: {temps}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="laya", description="Laya ModernBERT training pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    # datagen
    p_dg = sub.add_parser("datagen", help="Generate synthetic training data")
    p_dg.add_argument("--n-synthetic", type=int, default=5000)
    p_dg.add_argument("--output", default="data/laya_training")
    p_dg.add_argument("--seed", type=int, default=42)
    p_dg.set_defaults(func=_cmd_datagen)

    # train
    p_tr = sub.add_parser("train", help="Train the Laya model")
    p_tr.add_argument("--config", default="src/laya/config/train_default.yaml")
    p_tr.add_argument("--resume", default=None, help="Checkpoint dir to resume from")
    p_tr.add_argument("--start-epoch", type=int, default=0, help="Epoch to resume from (0-indexed)")
    p_tr.set_defaults(func=_cmd_train)

    # eval
    p_ev = sub.add_parser("eval", help="Evaluate a trained model")
    p_ev.add_argument("--checkpoint", default="checkpoints/laya/best")
    p_ev.add_argument("--test-data", default="data/laya_training/test.jsonl")
    p_ev.set_defaults(func=_cmd_eval)

    # calibrate
    p_cal = sub.add_parser("calibrate", help="Post-training temperature scaling")
    p_cal.add_argument("--checkpoint", default="checkpoints/laya/best")
    p_cal.add_argument("--val-data", default="data/laya_training/val.jsonl")
    p_cal.set_defaults(func=_cmd_calibrate)

    # export
    p_ex = sub.add_parser("export", help="Export model to ONNX")
    p_ex.add_argument("--checkpoint", default="checkpoints/laya/best")
    p_ex.add_argument("--output", default=None, help="Output directory (defaults to checkpoint dir)")
    p_ex.set_defaults(func=_cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
