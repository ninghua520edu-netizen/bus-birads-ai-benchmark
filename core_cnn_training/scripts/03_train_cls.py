#!/usr/bin/env python3
"""5-fold BUS-BRA classification. Train ONLY on BUS-BRA.

Saves OOF / per-fold predictions under outputs/cls/{model}/fold{k}/.
Does NOT invent metrics — reports only from actual forward passes.

Examples:
  python scripts/03_train_cls.py --dry-run --folds 1
  python scripts/03_train_cls.py --hw configs/hw_rtx5000_ada.yaml --folds 1,2,3,4,5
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
from src.splits import busbra_fold_masks  # noqa: E402


def load_yaml(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_hw(cfg: dict, hw: dict) -> dict:
    out = dict(cfg)
    if not hw:
        return out
    train = dict(out.get("train", {}))
    train["amp"] = hw.get("amp", train.get("amp", True))
    train["epochs"] = hw.get("max_epochs", train.get("epochs", 40))
    train["lr"] = hw.get("lr", train.get("lr", 1e-4))
    train["weight_decay"] = hw.get("weight_decay", train.get("weight_decay", 1e-4))
    train["early_stop_patience"] = hw.get("early_stop_patience", train.get("early_stop_patience", 8))
    bs_map = hw.get("batch_size", {})
    if isinstance(bs_map, dict):
        train["batch_size_map"] = bs_map
        train["batch_size"] = bs_map.get("resnet50", train.get("batch_size", 32))
    elif bs_map:
        train["batch_size"] = int(bs_map)
    out["train"] = train
    out["img_size"] = hw.get("img_size", out.get("img_size", 224))
    out["num_workers"] = hw.get("num_workers", out.get("num_workers", 4))
    out["pin_memory"] = hw.get("pin_memory", out.get("pin_memory", True))
    out["seed"] = hw.get("seed", out.get("seed", SEED))
    return out


def _batch_size_for(model: str, train_cfg: dict) -> int:
    m = train_cfg.get("batch_size_map") or {}
    key = model.lower().replace("-", "_")
    if key in m:
        return int(m[key])
    aliases = {"efficientnetb0": "efficientnet_b0", "convnextt": "convnext_tiny"}
    key2 = aliases.get(key.replace("_", ""), key)
    if key2 in m:
        return int(m[key2])
    return int(train_cfg.get("batch_size", 32))


def run_fold(
    fold_k: int,
    model_name: str,
    cfg: dict,
    dry_run: bool = False,
) -> Path:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    from src.datasets import BusImageDataset, collate_bus
    from src.models import ClassifierWrapper, build_classifier
    from src.transforms import build_eval_tf, build_train_tf
    from src.metrics import auc_score

    set_seed(int(cfg.get("seed", SEED)))
    man = manifests_dir()
    images = pd.read_csv(man / "busbra_images.csv")
    folds = pd.read_csv(man / "busbra_folds.csv")
    # Align
    folds = folds.copy()
    if "patient_id" not in folds.columns and "Case" in folds.columns:
        folds = folds.rename(columns={"Case": "patient_id", "ID": "image_id"})
    merged = images.merge(
        folds.drop(columns=[c for c in ["Pathology", "pathology"] if c in folds.columns], errors="ignore"),
        on="image_id",
        how="inner",
        suffixes=("", "_f"),
    )
    if "patient_id_f" in merged.columns:
        merged["patient_id"] = merged["patient_id"].fillna(merged["patient_id_f"])

    split_mode = cfg.get("train", {}).get("split_mode", "official")
    masks = busbra_fold_masks(merged, fold_k, mode=split_mode, case_col="patient_id")
    train_df = merged.loc[masks["train"]].reset_index(drop=True)
    valid_df = merged.loc[masks["valid"]].reset_index(drop=True)
    test_df = merged.loc[masks["test"]].reset_index(drop=True)

    input_mode = cfg.get("train", {}).get("input_mode", "whole")
    img_size = int(cfg.get("img_size", 224))
    bs = _batch_size_for(model_name, cfg.get("train", {}))
    nw = 0 if dry_run else int(cfg.get("num_workers", 4))

    train_ds = BusImageDataset(train_df, transform=build_train_tf(img_size), input_mode=input_mode)
    valid_ds = BusImageDataset(valid_df, transform=build_eval_tf(img_size), input_mode=input_mode)
    test_ds = BusImageDataset(test_df, transform=build_eval_tf(img_size), input_mode=input_mode)

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=nw,
        pin_memory=bool(cfg.get("pin_memory", True)), collate_fn=collate_bus,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=bs, shuffle=False, num_workers=nw,
        pin_memory=bool(cfg.get("pin_memory", True)), collate_fn=collate_bus,
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False, num_workers=nw,
        pin_memory=bool(cfg.get("pin_memory", True)), collate_fn=collate_bus,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = bool(cfg.get("train", {}).get("pretrained", True)) and not dry_run
    backbone = build_classifier(model_name, num_classes=1, pretrained=pretrained)
    model = ClassifierWrapper(backbone, num_classes=1).to(device)

    # class weight from train labels
    y_tr = train_df["label"].to_numpy()
    pos = max(1, int(y_tr.sum()))
    neg = max(1, int((y_tr == 0).sum()))
    pos_weight = torch.tensor([neg / pos], device=device, dtype=torch.float32)
    use_cw = bool(cfg.get("train", {}).get("class_weight", True))
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight if use_cw else None)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("train", {}).get("lr", 1e-4)),
        weight_decay=float(cfg.get("train", {}).get("weight_decay", 1e-4)),
    )
    use_amp = bool(cfg.get("train", {}).get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    tag = model_name if input_mode in ("whole","full","image") else f"{model_name}_{input_mode}"
    out_dir = outputs_dir() / "cls" / tag / f"fold{fold_k}"
    out_dir.mkdir(parents=True, exist_ok=True)

    def eval_loader(loader):
        model.eval()
        probs, labels, ids, pids = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                x = batch["image"].to(device)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(x)
                p = torch.sigmoid(logits).float().cpu().numpy()
                probs.append(p)
                labels.append(batch["label"].numpy())
                ids.extend(batch["image_id"])
                pids.extend(batch["patient_id"])
                if dry_run:
                    break
        if not probs:
            return np.array([]), np.array([]), [], []
        return np.concatenate(probs), np.concatenate(labels), ids, pids

    epochs = 1 if dry_run else int(cfg.get("train", {}).get("epochs", 40))
    patience = int(cfg.get("train", {}).get("early_stop_patience", 8))
    best_auc = -1.0
    best_state = None
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for bi, batch in enumerate(train_loader):
            x = batch["image"].to(device)
            y = batch["label"].float().to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(x)
                loss = crit(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))
            if dry_run:
                break
        v_prob, v_lab, _, _ = eval_loader(valid_loader)
        vauc = float(auc_score(v_lab, v_prob)) if len(v_lab) and len(np.unique(v_lab)) > 1 else float("nan")
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "valid_auc": vauc})
        print(f"fold{fold_k} epoch {epoch}: loss={np.mean(losses):.4f} valid_auc={vauc:.4f}")
        if dry_run:
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            break
        if vauc == vauc and vauc > best_auc:  # not nan
            best_auc = vauc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Predictions on valid + test (OOF pieces)
    for split_name, loader, df in [
        ("valid", valid_loader, valid_df),
        ("test", test_loader, test_df),
    ]:
        prob, lab, ids, pids = eval_loader(loader)
        if dry_run and len(prob) == 0:
            continue
        pred = pd.DataFrame(
            {
                "image_id": ids,
                "patient_id": pids,
                "label": lab[: len(ids)],
                "prob": prob[: len(ids)],
                "fold": fold_k,
                "split": split_name,
                "model": model_name,
                "dry_run": dry_run,
            }
        )
        pred.to_csv(out_dir / f"preds_{split_name}.csv", index=False)
        if len(lab) and len(np.unique(lab[: len(ids)])) > 1:
            print(f"  {split_name} AUC={auc_score(lab[:len(ids)], prob[:len(ids)]):.4f} (n={len(ids)})")

    ckpt = {
        "model": model_name,
        "fold": fold_k,
        "seed": int(cfg.get("seed", SEED)),
        "img_size": img_size,
        "input_mode": input_mode,
        "split_mode": split_mode,
        "dry_run": dry_run,
        "best_valid_auc": best_auc if not dry_run else None,
        "history": history,
        "note": "Metrics above come from this run only; dry-run is not paper-ready.",
    }
    (out_dir / "metrics.json").write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
    if best_state is not None and not dry_run:
        torch.save({"state_dict": best_state, "meta": ckpt}, out_dir / "model.pt")
    elif dry_run and best_state is not None:
        torch.save({"state_dict": best_state, "meta": ckpt}, out_dir / "model_dryrun.pt")
    print(f"Wrote {out_dir}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--hw", type=str, default=None, help="e.g. configs/hw_rtx5000_ada.yaml")
    ap.add_argument("--model", type=str, default="resnet50")
    ap.add_argument("--folds", type=str, default="1,2,3,4,5", help="1-indexed folds")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--input-mode", type=str, default=None)
    ap.add_argument("--split-mode", type=str, default=None)
    args = ap.parse_args()

    cfg = load_yaml(Path(args.config))
    if args.hw:
        cfg = merge_hw(cfg, load_yaml(Path(args.hw)))
    if args.split_mode:
        cfg.setdefault("train", {})["split_mode"] = args.split_mode
    if args.input_mode:
        cfg.setdefault("train", {})["input_mode"] = args.input_mode

    try:
        import torch  # noqa: F401
    except ImportError:
        print("ERROR: torch not installed. Install PyTorch (with CUDA if using GPU) per requirements.txt.")
        sys.exit(2)

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    for k in folds:
        run_fold(k, args.model, cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
