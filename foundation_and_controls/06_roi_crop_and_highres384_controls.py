#!/usr/bin/env python3
"""P0-3 (Isolated Pure-Public Supplemental Experiment):
End-to-End Lesion BBox-ROI (+20% margin) & High-Resolution (384x384) Controls.

Directly answers Reviewer #2's critical resolution & framing question:
  - How much of the <10 mm, pure DCIS, calcification-tracking (0.471-0.604), and BUSI-WHU
    generalization deficit is caused by 224x224 whole-frame downsampling vs inherent model limits?
  - Does end-to-end lesion ROI cropping erase latent Dataset-ID site encoding?

Trains 3 controlled 5-fold architectures on identical pure-public BUS-BRA splits (seed=20260528):
  A. EffNetB0_Whole_384       : Whole-frame 384x384 aspect-preserving letterbox (high-res CNN)
  B. EffNetB0_BBoxROI20_224   : End-to-end BBox-ROI (+20% margin, [x,y,w,h]) 224x224 direct stretch
  C. USFM_LoRA_BBoxROI20_224  : End-to-end BBox-ROI (+20% margin, [x,y,w,h]) 224x224 USFM-LoRA (r=8, blocks 8..11)

Evaluated on BUS-BRA OOF, BrEaST (vs Ordinal BI-RADS 0.930 + <10 mm + Pure DCIS + Dual Calcifications),
strictly unseen BUSI-WHU (816), and Padding-Free Tight-ROI Dataset-ID probing (>0.90 check).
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
    extract_penultimate_patient_feats,
    get_device,
    infer_ensemble_logits,
    infer_model_logits,
    load_pure_public_manifest,
    make_cf_rgb,
    patient_mean_logit,
    run_dataset_id_probe,
    set_all_seeds,
    sha256_file,
)

OUT_DIR = SUPP_OUT / "p0_3_roi_and_highres384"


class _PenultimateFeatureAdapter(nn.Module):
    """Expose pooled 2D penultimate embeddings for both EffNetB0Classifier (1280-D) and USFMLoRAClassifier (768-D)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model.forward_features(x) if hasattr(self.model, "forward_features") else self.model.backbone(x)
        assert out.ndim == 2 and out.shape[1] in (768, 1280), f"Unexpected penultimate shape {tuple(out.shape)}"
        return out


def run_config(
    tag: str,
    arch: str,
    input_mode: str,
    img_size: int,
    prep_mode: str,
    man_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    device: torch.device,
) -> dict:
    t0 = time.time()
    train_tf = build_pil_tf(img_size, mode=prep_mode, train=True)
    eval_tf = build_pil_tf(img_size, mode=prep_mode, train=False)
    bus_df = man_df[man_df["cohort"] == "BUS-BRA"].copy().reset_index(drop=True)

    bus_cache: dict[str, Image.Image] = {}
    for _, r in bus_df.iterrows():
        p = str(r["image_path"])
        if p not in bus_cache:
            if input_mode == "whole":
                bus_cache[p] = Image.open(p).convert("RGB")
            else:
                bus_cache[p] = Image.fromarray(make_cf_rgb(p, r.get("mask_path", None), r.get("bbox", None), input_mode))

    ckpt_root = OUT_DIR / f"checkpoints/{tag}"
    pred_dir = OUT_DIR / "predictions"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    cache_path = ckpt_root / "_eval_cache.json"
    req_preds = [
        pred_dir / f"{tag}_busbra_patient.csv",
        pred_dir / f"{tag}_breast_patient.csv",
        pred_dir / f"{tag}_whu_patient.csv",
        ckpt_root / "SHA256SUMS.txt",
    ]
    if cache_path.is_file() and all(p.is_file() for p in req_preds):
        print(f"[P0-3 {tag}] Loaded verified cached evaluation summary.", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    oof_frames = []
    fold_models: list[nn.Module] = []
    ckpt_hashes = {}
    oof_fold_map: dict[str, int] = {}
    ckpt_fname = "model_state.pt" if arch == "effnet" else "lora_state.pt"

    for k in range(1, 6):
        tf_s = time.time()
        set_all_seeds(SEED + (400 if img_size == 384 else (500 if arch == "effnet" else 600)) + k)
        sp_k = splits_df[splits_df["fold"] == k]
        tr_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "train"]["image_id"]))].reset_index(drop=True)
        va_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "valid"]["image_id"]))].reset_index(drop=True)
        te_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "test"]["image_id"]))].reset_index(drop=True)
        for pid in te_df["patient_id"].astype(str).unique():
            oof_fold_map[pid] = k

        bs_tr = 16 if img_size >= 384 else 32
        bs_ev = 32 if img_size >= 384 else 64
        va_loader = DataLoader(FlexImageDataset(va_df, eval_tf, mode="whole", pil_cache=bus_cache), batch_size=bs_ev, shuffle=False, num_workers=0)
        te_loader = DataLoader(FlexImageDataset(te_df, eval_tf, mode="whole", pil_cache=bus_cache), batch_size=bs_ev, shuffle=False, num_workers=0)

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
            tr_loader = DataLoader(FlexImageDataset(tr_df, train_tf, mode="whole", pil_cache=bus_cache), batch_size=bs_tr, shuffle=True, num_workers=0)
            y_tr = tr_df["label"].to_numpy()
            pos_w = torch.tensor([max(1, int((y_tr == 0).sum())) / max(1, int(y_tr.sum()))], device=device, dtype=torch.float32)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            if arch == "effnet":
                trainable = list(model.parameters())
                opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)
                max_epochs, patience = 30, 7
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
        ldr = DataLoader(FlexImageDataset(sub, eval_tf, mode=input_mode), batch_size=bs_ev, shuffle=False, num_workers=0)
        _, cpat = infer_ensemble_logits(fold_models, ldr, device)
        cpat.to_csv(pred_dir / f"{tag}_{ctag}_patient.csv", index=False)
        ext_pats[cn] = cpat

    # Padding-free Tight-ROI Dataset-ID Probing across all 3 pure-public cohorts
    pf_tf = build_pil_tf(img_size, mode="stretch", train=False)
    feat_models = [_PenultimateFeatureAdapter(m).eval() for m in fold_models]
    f3, p3 = extract_penultimate_patient_feats(feat_models, man_df, pf_tf, device, mode="roi_tight", oof_fold_map=oof_fold_map)
    did_roi = run_dataset_id_probe(f3, p3)

    br_suite = eval_breast_clinical_suite(ext_pats["BrEaST"])
    res = {
        "model": tag,
        "arch": arch,
        "input_mode": input_mode,
        "img_size": img_size,
        "preprocessing": prep_mode,
        "elapsed_sec": round(time.time() - t0, 1),
        "busbra_oof_auroc": float(roc_auc_score(oof_pat["label"], oof_pat["logit"])),
        "whu_auroc": float(roc_auc_score(ext_pats["BUSI-WHU"]["label"], ext_pats["BUSI-WHU"]["logit"])),
        "breast_suite": br_suite,
        "dataset_id_padfree_roi3c": did_roi,
    }
    print(
        f"[P0-3 {tag}] OOF={res['busbra_oof_auroc']:.3f} | BrEaST={br_suite['overall_auroc']:.3f} (vs Ord P={br_suite['p_delong_vs_ord_252']:.4f}) | "
        f"WHU={res['whu_auroc']:.3f} | <10mm={100*br_suite['lt10_iso88_sens']:.1f}% | DCIS={100*br_suite['pure_dcis_iso88_sens']:.1f}% | "
        f"CalcTrack={br_suite['calc_track_auroc']:.3f} (P={br_suite['calc_track_spearman_p']:.3f}) | "
        f"WithinCalc={br_suite['within_calc_malig_auroc']:.3f} | DataID_ROI={did_roi['dataset_id_macro_auroc']:.4f}",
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

    r_384 = run_config("effnetb0_whole_384", "effnet", "whole", 384, "letterbox", man_df, splits_df, device)
    r_eff_roi = run_config("effnetb0_bbox_roi20_224", "effnet", "roi_margin20", 224, "stretch", man_df, splits_df, device)
    r_usfm_roi = run_config("usfm_lora_bbox_roi20_224", "usfm_lora", "roi_margin20", 224, "stretch", man_df, splits_df, device)

    summary = {
        "EffNetB0_Whole_384": r_384,
        "EffNetB0_BBoxROI20_224": r_eff_roi,
        "USFM_LoRA_BBoxROI20_224": r_usfm_roi,
    }
    (OUT_DIR / "p0_3_roi_and_highres384_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for tag in ("effnetb0_whole_384", "effnetb0_bbox_roi20_224", "usfm_lora_bbox_roi20_224"):
        cp = OUT_DIR / f"checkpoints/{tag}/_eval_cache.json"
        if cp.is_file():
            cp.unlink()
    print("[P0-3] Saved complete pure-public BBox-ROI + High-Res 384 summary.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
