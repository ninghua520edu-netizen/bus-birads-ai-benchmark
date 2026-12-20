#!/usr/bin/env python3
"""Shortcut-learning ablation: whole / gt_roi / bbox_roi / background / bbox_fill / inpaint.

Retrains or evaluates with different input_mode. Prefer evaluating the same
architecture; for a full paper run, train one model per mode on BUS-BRA.

Never reports fabricated AUCs — requires real preds or launches train.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.paths import outputs_dir  # noqa: E402
from src.seed import SEED, set_seed  # noqa: E402
from src.metrics import bootstrap_auc_ci  # noqa: E402


def collect_test_auc(model: str, mode_tag: str) -> dict | None:
    root = outputs_dir() / "cls" / f"{model}_{mode_tag}"
    # fallback: model dir with input_mode in metrics
    frames = []
    candidates = list((outputs_dir() / "cls").glob(f"*fold*/preds_test.csv"))
    for p in sorted((outputs_dir() / "cls").rglob("preds_test.csv")):
        want = model if mode_tag == "whole" else f"{model}_{mode_tag}"
        if p.parent.parent.name != want:
            continue
        meta = p.parent / "metrics.json"
        if meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            if m.get("input_mode") != mode_tag and mode_tag != "whole":
                continue
            if mode_tag == "whole" and m.get("input_mode", "whole") not in ("whole", "full", "image"):
                continue
        df = pd.read_csv(p)
        if df.get("dry_run", pd.Series([False])).astype(bool).any():
            continue
        frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    return bootstrap_auc_ci(df["label"].to_numpy(), df["prob"].to_numpy())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="resnet50")
    ap.add_argument("--modes", type=str, default="whole,gt_roi,bbox_roi,background,bbox_fill,inpaint")
    ap.add_argument("--train", action="store_true", help="Launch 03_train_cls per mode (fold 1 by default)")
    ap.add_argument("--folds", type=str, default="1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--hw", type=str, default="configs/hw_rtx5000_ada.yaml")
    args = ap.parse_args()
    set_seed(SEED)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = {}
    for mode in modes:
        if args.train:
            cmd = [
                sys.executable,
                str(REPO / "scripts" / "03_train_cls.py"),
                "--model", args.model,
                "--folds", args.folds,
                "--input-mode", mode, "--split-mode", "patient_safe_val",
                "--hw", str(REPO / args.hw) if not Path(args.hw).is_absolute() else args.hw,
            ]
            if args.dry_run:
                cmd.append("--dry-run")
            print("RUN", " ".join(cmd))
            subprocess.check_call(cmd, cwd=str(REPO))
        stats = collect_test_auc(args.model, mode)
        results[mode] = stats
        print(mode, stats)

    out = outputs_dir() / "ablation_shortcut"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "model": args.model,
                "results": results,
                "note": "null entries mean no non-dry-run preds yet; gt_roi is upper-bound only.",
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
