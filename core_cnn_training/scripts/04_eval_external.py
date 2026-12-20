#!/usr/bin/env python3
"""Apply frozen BUS-BRA models to BrEaST (primary) and BUSI-WHU (secondary).

Thresholds & calibration MUST be fixed on BUS-BRA only (OOF/valid).
Never tunе on external sets.

Writes outputs/external/{model}/... with real metrics from loaded checkpoints.
If no checkpoint exists, exits with a clear message (no fake AUCs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.seed import SEED, set_seed  # noqa: E402
from src.paths import manifests_dir, outputs_dir  # noqa: E402
from src.metrics import (  # noqa: E402
    bootstrap_auc_ci,
    brier,
    calibration_curve_data,
    summarize_predictions,
    youden_threshold,
    delong_roc_test,
)


def _birads_to_score(val) -> float:
    """Map BI-RADS to a crude malignancy score for baseline comparison."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().lower()
    mapping = {
        "1": 0.05, "2": 0.1, "3": 0.2,
        "4": 0.5, "4a": 0.35, "4b": 0.55, "4c": 0.75,
        "5": 0.9, "6": 0.95,
    }
    if s in mapping:
        return mapping[s]
    try:
        v = float(s)
        return mapping.get(str(int(v)), min(0.95, max(0.05, v / 5.0)))
    except Exception:
        return np.nan


def load_oof_threshold(model_name: str) -> float | None:
    """Fit Youden threshold on concatenated BUS-BRA valid preds across folds."""
    root = outputs_dir() / "cls" / model_name  # threshold always from whole-image model unless --threshold
    frames = []
    for p in sorted(root.glob("fold*/preds_valid.csv")):
        frames.append(pd.read_csv(p))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    if df.get("dry_run", pd.Series([False])).astype(bool).any():
        print("WARN: valid preds include dry_run — threshold not paper-ready")
    return youden_threshold(df["label"].to_numpy(), df["prob"].to_numpy())


def predict_manifest(model_name: str, fold_k: int, manifest: pd.DataFrame, img_size: int, input_mode: str, device):
    import torch
    from torch.utils.data import DataLoader
    from src.datasets import BusImageDataset, collate_bus
    from src.models import ClassifierWrapper, build_classifier
    from src.transforms import build_eval_tf

    tag = model_name if input_mode in ("whole","full","image") else f"{model_name}_{input_mode}"
    ckpt_path = outputs_dir() / "cls" / tag / f"fold{fold_k}" / "model.pt"
    if not ckpt_path.exists():
        return None
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    backbone = build_classifier(model_name, num_classes=1, pretrained=False)
    model = ClassifierWrapper(backbone, num_classes=1).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    ds = BusImageDataset(manifest, transform=build_eval_tf(img_size), input_mode=input_mode)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_bus)
    probs, labels, ids, pids = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            logits = model(x)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(batch["label"].numpy())
            ids.extend(batch["image_id"])
            pids.extend(batch["patient_id"])
    return pd.DataFrame(
        {
            "image_id": ids,
            "patient_id": pids,
            "label": np.concatenate(labels),
            "prob": np.concatenate(probs),
            "fold": fold_k,
            "model": model_name,
        }
    )


def ensemble_mean(pred_frames: list[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat(pred_frames, ignore_index=True)
    g = df.groupby(["image_id", "patient_id", "label"], as_index=False)["prob"].mean()
    return g


def eval_external(name: str, csv_name: str, model_name: str, thr: float, img_size: int, input_mode: str):
    import torch

    man = manifests_dir()
    manifest = pd.read_csv(man / csv_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = []
    for k in range(1, 6):
        pred = predict_manifest(model_name, k, manifest, img_size, input_mode, device)
        if pred is None:
            print(f"Missing checkpoint fold{k} for {model_name}")
            continue
        frames.append(pred)
    if not frames:
        print(f"No checkpoints for {model_name}; skip {name}. Run scripts/03_train_cls.py first.")
        return None
    ens = ensemble_mean(frames)
    # BI-RADS baseline if column present
    if "birads" in manifest.columns:
        bmap = manifest.set_index("image_id")["birads"].to_dict()
        ens["birads_score"] = ens["image_id"].map(lambda i: _birads_to_score(bmap.get(i)))

    summary = summarize_predictions(ens["label"].to_numpy(), ens["prob"].to_numpy(), thr=thr)
    summary["dataset"] = name
    summary["model"] = model_name
    summary["threshold_source"] = "BUS-BRA_valid_Youden"
    summary["n"] = int(len(ens))
    cal = calibration_curve_data(ens["label"].to_numpy(), ens["prob"].to_numpy())
    summary["ece"] = cal["ece"]
    summary["brier"] = brier(ens["label"].to_numpy(), ens["prob"].to_numpy())

    if "birads_score" in ens.columns and ens["birads_score"].notna().any():
        m = ens["birads_score"].notna()
        dl = delong_roc_test(
            ens.loc[m, "label"].to_numpy(),
            ens.loc[m, "prob"].to_numpy(),
            ens.loc[m, "birads_score"].to_numpy(),
        )
        summary["delong_vs_birads"] = dl

    out = outputs_dir() / "external" / (model_name if input_mode in ("whole","full","image") else f"{model_name}_{input_mode}") / name
    out.mkdir(parents=True, exist_ok=True)
    ens.to_csv(out / "preds_ensemble.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    # DCA stub (empty template — fill after real probs exist)
    (out / "dca_TEMPLATE.md").write_text(
        "# Decision Curve Analysis (template)\n\n"
        "Compute net benefit over threshold probability grid using `preds_ensemble.csv`.\n"
        "Do not paste fabricated NB curves. Implement in a follow-up notebook/script.\n",
        encoding="utf-8",
    )
    print(f"{name}: AUC={summary['auc']:.4f} [{summary['ci_low']:.4f},{summary['ci_high']:.4f}] n={summary['n']}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="resnet50")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--input-mode", type=str, default="whole")
    ap.add_argument("--threshold", type=float, default=None, help="Override; default=BUS-BRA OOF Youden")
    args = ap.parse_args()
    set_seed(SEED)

    thr = args.threshold if args.threshold is not None else load_oof_threshold(args.model)
    if thr is None:
        print("No BUS-BRA valid predictions found — cannot fix threshold. Train first.")
        sys.exit(2)
    print(f"Using threshold={thr:.4f} (BUS-BRA valid Youden unless overridden)")

    eval_external("breast", "breast_external.csv", args.model, thr, args.img_size, args.input_mode)
    if args.input_mode in ("whole", "full", "image"):
        eval_external("whu", "whu_external.csv", args.model, thr, args.img_size, args.input_mode)


if __name__ == "__main__":
    main()
