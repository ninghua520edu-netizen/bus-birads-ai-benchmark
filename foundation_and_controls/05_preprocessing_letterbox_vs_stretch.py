#!/usr/bin/env python3
"""P0-2 (Isolated Pure-Public Supplemental Experiment):
Unified Preprocessing Matched Ablations eliminating letterbox-vs-stretch confounding:
  A. EfficientNet-B0 trained with 224x224 bicubic DIRECT STRETCH (exact preprocessing parity
     with USFM, USF-MAE, and ImageNet ViT-B/16).
  B. USFM-LoRA (r=8, alpha=16, blocks 8..11) trained with 224x224 aspect-preserving LETTERBOX
     padding (exact preprocessing parity with ResNet-50 and EfficientNet-B0).

Both trained on identical pure-public BUS-BRA 5-fold patient-disjoint splits (seed=20260528),
per-fold checkpoint-resumable, evaluated on BUS-BRA OOF, BrEaST (vs Ordinal/Integer BI-RADS +
subgroups), BUSI-WHU (816), Mode B counterfactuals (whole, background, bbox_fill, shape, shape_inv
on BrEaST & BUSI-WHU), zero-scaling Synthetic Console-UI stress test, and Padding-Free Dataset-ID probing.
"""
from __future__ import annotations
import os

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

SUPP_ROOT = Path(os.environ.get("BUS_SUPP_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(SUPP_ROOT))
from common_p0_p2 import (  # noqa: E402
    SEED,
    SUPP_OUT,
    USFM_CKPT,
    V1_OUT,
    EffNetB0Classifier,
    FlexImageDataset,
    USFMLoRAClassifier,
    build_pil_tf,
    eval_breast_clinical_suite,
    eval_synthetic_console_ui_suite,
    extract_penultimate_patient_feats,
    get_device,
    infer_ensemble_logits,
    infer_model_logits,
    load_pure_public_manifest,
    patient_mean_logit,
    run_dataset_id_probe,
    set_all_seeds,
    sha256_file,
)

OUT_DIR = SUPP_OUT / "p0_2_preprocessing_matched"
MODE_B_LIST = ["whole", "background", "bbox_fill", "shape", "shape_inv"]


class _PenultimateFeatureAdapter(nn.Module):
    """Expose pooled 2D penultimate embeddings for both EffNetB0Classifier (1280-D) and USFMLoRAClassifier (768-D)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model.forward_features(x) if hasattr(self.model, "forward_features") else self.model.backbone(x)
        assert out.ndim == 2 and out.shape[1] in (768, 1280), f"Unexpected penultimate shape {tuple(out.shape)}"
        return out


def train_eval_experiment(
    tag: str,
    arch: str,
    prep_mode: str,
    man_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    bus_pil_cache: dict[str, Image.Image],
    device: torch.device,
) -> dict:
    t0 = time.time()
    train_tf = build_pil_tf(224, mode=prep_mode, train=True)
    eval_tf = build_pil_tf(224, mode=prep_mode, train=False)
    bus_df = man_df[man_df["cohort"] == "BUS-BRA"].copy().reset_index(drop=True)

    ckpt_root = OUT_DIR / f"checkpoints/{tag}"
    pred_dir = OUT_DIR / "predictions"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    cache_path = ckpt_root / "_eval_cache.json"
    req_preds = [
        pred_dir / f"{tag}_busbra_patient.csv",
        pred_dir / f"{tag}_breast_patient.csv",
        pred_dir / f"{tag}_whu_patient.csv",
        pred_dir / f"{tag}_mode_b_patient.csv",
        ckpt_root / "SHA256SUMS.txt",
    ]
    if cache_path.is_file() and all(p.is_file() for p in req_preds):
        print(f"[P0-2 {tag}] Loaded verified cached evaluation summary.", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    oof_frames = []
    fold_models: list[nn.Module] = []
    ckpt_hashes = {}
    oof_fold_map: dict[str, int] = {}
    ckpt_fname = "model_state.pt" if arch == "effnet" else "lora_state.pt"

    for k in range(1, 6):
        tf_s = time.time()
        set_all_seeds(SEED + (200 if arch == "effnet" else 300) + k)
        sp_k = splits_df[splits_df["fold"] == k]
        tr_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "train"]["image_id"]))].reset_index(drop=True)
        va_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "valid"]["image_id"]))].reset_index(drop=True)
        te_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "test"]["image_id"]))].reset_index(drop=True)
        for pid in te_df["patient_id"].astype(str).unique():
            oof_fold_map[pid] = k

        va_loader = DataLoader(FlexImageDataset(va_df, eval_tf, pil_cache=bus_pil_cache), batch_size=64, shuffle=False, num_workers=0)
        te_loader = DataLoader(FlexImageDataset(te_df, eval_tf, pil_cache=bus_pil_cache), batch_size=64, shuffle=False, num_workers=0)

        fdir = ckpt_root / f"fold{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        sp_path = fdir / ckpt_fname

        if arch == "effnet":
            model: nn.Module = EffNetB0Classifier().to(device)
        else:
            model = USFMLoRAClassifier(USFM_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05).to(device)

        if sp_path.exists():
            saved = torch.load(sp_path, map_location="cpu", weights_only=False)
            if arch == "effnet":
                model.load_state_dict(saved["state_dict"])
            else:
                model.load_trainable_state_dict(saved["trainable_state_dict"])
            best_ep, best_auc = saved["meta"]["best_epoch"], saved["meta"]["valid_auc"]
            print(f"  [{tag} Fold {k}] Resumed (best_ep={best_ep}, valid_AUC={best_auc:.4f})", flush=True)
        else:
            tr_loader = DataLoader(FlexImageDataset(tr_df, train_tf, pil_cache=bus_pil_cache), batch_size=32, shuffle=True, num_workers=0)
            y_tr = tr_df["label"].to_numpy()
            pos_w = torch.tensor([max(1, int((y_tr == 0).sum())) / max(1, int(y_tr.sum()))], device=device, dtype=torch.float32)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            if arch == "effnet":
                trainable = list(model.parameters())
                opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)
                max_epochs, patience = 35, 8
                sched = None
            else:
                trainable = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=1e-2)
                max_epochs, patience = 25, 6
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)

            best_auc, best_state, best_ep, stale = -1.0, None, 0, 0
            for ep in range(1, max_epochs + 1):
                model.train()
                for b in tr_loader:
                    x, y = b["image"].to(device), b["label"].float().to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(x), y)
                    loss.backward()
                    if arch != "effnet":
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                if sched is not None:
                    sched.step()
                va_pat = patient_mean_logit(infer_model_logits(model, va_loader, device))
                if device.type == "mps":
                    torch.mps.synchronize()
                    torch.mps.empty_cache()
                va_auc = float(roc_auc_score(va_pat["label"], va_pat["logit"]))
                if va_auc > best_auc + 1e-6:
                    best_auc, best_ep, stale = va_auc, ep, 0
                    if arch == "effnet":
                        best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
                    else:
                        best_state = model.trainable_state_dict()
                else:
                    stale += 1
                    if stale >= patience:
                        break
            assert best_state is not None
            if arch == "effnet":
                model.load_state_dict(best_state)
                torch.save({"state_dict": best_state, "meta": {"fold": k, "best_epoch": best_ep, "valid_auc": best_auc}}, sp_path)
            else:
                model.load_trainable_state_dict(best_state)
                torch.save({"trainable_state_dict": best_state, "meta": {"fold": k, "best_epoch": best_ep, "valid_auc": best_auc}}, sp_path)

        model.eval()
        te_preds = infer_model_logits(model, te_loader, device)
        te_preds["fold"] = k
        oof_frames.append(te_preds)
        ckpt_hashes[f"fold{k}"] = sha256_file(sp_path)
        fold_models.append(model)
        te_pat = patient_mean_logit(te_preds)
        print(
            f"  [{tag} Fold {k}] best_ep={best_ep:2d} | valid_AUC={best_auc:.4f} | "
            f"test_AUC={roc_auc_score(te_pat['label'], te_pat['logit']):.4f} ({time.time()-tf_s:.1f}s)",
            flush=True,
        )
        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    (ckpt_root / "SHA256SUMS.txt").write_text("\n".join(f"{h}  {f}/{ckpt_fname}" for f, h in ckpt_hashes.items()) + "\n", encoding="utf-8")

    oof_img = pd.concat(oof_frames, ignore_index=True).sort_values("image_id").reset_index(drop=True)
    oof_pat = patient_mean_logit(oof_img)
    oof_pat.to_csv(pred_dir / f"{tag}_busbra_patient.csv", index=False)

    ext_pats = {}
    for cn, ctag in [("BrEaST", "breast"), ("BUSI-WHU", "whu")]:
        sub = man_df[man_df["cohort"] == cn].reset_index(drop=True)
        ldr = DataLoader(FlexImageDataset(sub, eval_tf, mode="whole"), batch_size=64, shuffle=False, num_workers=0)
        _, cpat = infer_ensemble_logits(fold_models, ldr, device)
        cpat.to_csv(pred_dir / f"{tag}_{ctag}_patient.csv", index=False)
        ext_pats[cn] = cpat

    # Mode B counterfactuals (whole, background, bbox_fill, shape, shape_inv) on BrEaST & BUSI-WHU
    mode_b: dict[str, dict[str, float]] = {}
    mode_b_dfs: list[pd.DataFrame] = []
    for cn in ["BrEaST", "BUSI-WHU"]:
        sub = man_df[man_df["cohort"] == cn].reset_index(drop=True)
        mode_b[cn] = {}
        for mode in MODE_B_LIST:
            ldr = DataLoader(FlexImageDataset(sub, eval_tf, mode=mode), batch_size=64, shuffle=False, num_workers=0)
            _, cpat = infer_ensemble_logits(fold_models, ldr, device)
            mode_b[cn][mode] = float(roc_auc_score(cpat["label"], cpat["logit"]))
            cpat_out = cpat.copy()
            cpat_out["model"] = tag
            cpat_out["cohort"] = cn
            cpat_out["mode"] = mode
            mode_b_dfs.append(cpat_out)
    pd.concat(mode_b_dfs, ignore_index=True).to_csv(pred_dir / f"{tag}_mode_b_patient.csv", index=False)

    # Synthetic Console-UI stress test on BrEaST & BUSI-WHU
    syn_ui = eval_synthetic_console_ui_suite(
        fold_models, man_df, eval_tf, device, is_lp=False, is_pil=True, cohorts=["BrEaST", "BUSI-WHU"]
    )

    # Padding-free Pure-Public Dataset-ID Probing (direct stretch whole 3-cohort + tight-ROI 3-cohort)
    pf_tf = build_pil_tf(224, mode="stretch", train=False)
    feat_models = [_PenultimateFeatureAdapter(m).eval() for m in fold_models]
    f3w, p3w = extract_penultimate_patient_feats(feat_models, man_df, pf_tf, device, mode="whole", oof_fold_map=oof_fold_map)
    did_3c = run_dataset_id_probe(f3w, p3w)
    f3r, p3r = extract_penultimate_patient_feats(feat_models, man_df, pf_tf, device, mode="roi_tight", oof_fold_map=oof_fold_map)
    did_roi = run_dataset_id_probe(f3r, p3r)

    res = {
        "model": tag,
        "arch": arch,
        "preprocessing": prep_mode,
        "elapsed_sec": round(time.time() - t0, 1),
        "busbra_oof_auroc": float(roc_auc_score(oof_pat["label"], oof_pat["logit"])),
        "whu_auroc": float(roc_auc_score(ext_pats["BUSI-WHU"]["label"], ext_pats["BUSI-WHU"]["logit"])),
        "breast_suite": eval_breast_clinical_suite(ext_pats["BrEaST"]),
        "mode_b": mode_b,
        "synthetic_console_ui": syn_ui,
        "dataset_id_padfree_whole3c": did_3c,
        "dataset_id_padfree_roi3c": did_roi,
    }
    print(
        f"[P0-2 {tag}] OOF={res['busbra_oof_auroc']:.3f} | BrEaST={res['breast_suite']['overall_auroc']:.3f} | "
        f"WHU={res['whu_auroc']:.3f} | SynUI_BrEaST_dAUC={syn_ui['BrEaST']['delta_auroc']:+.4f} | "
        f"DataID_Whole={did_3c['dataset_id_macro_auroc']:.4f} | DataID_ROI={did_roi['dataset_id_macro_auroc']:.4f}",
        flush=True,
    )
    cache_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    del fold_models
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    return res


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    set_all_seeds(SEED)
    man_df = load_pure_public_manifest()
    splits_df = pd.read_csv(V1_OUT / "predictions/busbra_patient_safe_splits.csv")
    bus_df = man_df[man_df["cohort"] == "BUS-BRA"].copy()
    bus_pil_cache = {str(p): Image.open(str(p)).convert("RGB") for p in bus_df["image_path"].unique()}

    res_eff_stretch = train_eval_experiment("effnetb0_direct_stretch", "effnet", "stretch", man_df, splits_df, bus_pil_cache, device)
    res_usfm_letterbox = train_eval_experiment("usfm_lora_letterbox", "usfm_lora", "letterbox", man_df, splits_df, bus_pil_cache, device)

    summary = {
        "EffNetB0_DirectStretch_224": res_eff_stretch,
        "USFM_LoRA_Letterbox_224": res_usfm_letterbox,
    }
    (OUT_DIR / "p0_2_preprocessing_matched_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for tag in ("effnetb0_direct_stretch", "usfm_lora_letterbox"):
        cp = OUT_DIR / f"checkpoints/{tag}/_eval_cache.json"
        if cp.is_file():
            cp.unlink()
    print("[P0-2] Saved complete pure-public preprocessing-matched ablation summary.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
