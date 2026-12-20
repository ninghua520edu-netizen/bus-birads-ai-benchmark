#!/usr/bin/env python3
"""P0-1 (Isolated Pure-Public Supplemental Experiment):
ImageNet-1K ViT-B/16 (Frozen LP + LoRA r=8, alpha=16, blocks 8..11) Control Backbone.

Decouples `ViT architecture + LoRA fine-tuning` from `Ultrasound self-supervised pretraining`
(USFM & USF-MAE) using the EXACT same timm ViT-B/16 architecture, identical 224x224 bicubic
direct-stretch preprocessing, identical pure-public BUS-BRA 5-fold patient-disjoint splits,
and identical LoRA hyperparameters. Evaluates:
  1. BUS-BRA OOF, BrEaST (complete ordinal vs integer BI-RADS + subgroups), BUSI-WHU (816).
  2. Mode B zero-shot structural counterfactuals (whole, background, bbox_fill, shape, shape_inv)
     on BOTH BrEaST and BUSI-WHU, persisting patient-level logits.
  3. Zero-scaling same-canvas synthetic console-UI stress test on BrEaST and BUSI-WHU.
  4. Germani-2026 Padding-Free Dataset-ID probing (3-cohort Stretch + 3-cohort Tight BBox-ROI).
"""
from __future__ import annotations
import os

import gc
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

SUPP_ROOT = Path(os.environ.get("BUS_SUPP_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(SUPP_ROOT))
from common_p0_p2 import (  # noqa: E402
    SEED,
    SUPP_OUT,
    V1_OUT,
    FlexImageDataset,
    ImageNetViTLoRAClassifier,
    build_pil_tf,
    eval_breast_clinical_suite,
    eval_synthetic_console_ui_suite,
    extract_penultimate_patient_feats,
    get_device,
    infer_ensemble_logits,
    infer_model_logits,
    load_imagenet_vit_encoder,
    load_pure_public_manifest,
    patient_mean_logit,
    run_dataset_id_probe,
    set_all_seeds,
    sha256_file,
)

OUT_DIR = SUPP_OUT / "p0_1_imagenet_vit"
MODE_B_LIST = ["whole", "background", "bbox_fill", "shape", "shape_inv"]


class _PooledEncoderAdapter(nn.Module):
    """Ensure extract_penultimate_patient_feats queries pooled 768-D CLS features (enc(x)), not 197x768 tokens."""

    def __init__(self, enc: nn.Module) -> None:
        super().__init__()
        self.enc = enc

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.enc(x)
        assert out.ndim == 2 and out.shape[1] == 768, f"Expected (B, 768) pooled features, got {tuple(out.shape)}"
        return out


def _verify_existing_lp_predictions(
    heads_path: Path,
    pred_dir: Path,
    bus_meta: pd.DataFrame,
    bus_x: np.ndarray,
    man_df: pd.DataFrame,
    feats: np.ndarray,
    splits_df: pd.DataFrame,
) -> tuple[bool, dict | None, np.ndarray | None, dict[str, pd.DataFrame] | None, float]:
    req_files = [
        pred_dir / "imagenet_vit_lp_busbra_patient.csv",
        pred_dir / "imagenet_vit_lp_breast_patient.csv",
        pred_dir / "imagenet_vit_lp_whu_patient.csv",
    ]
    if not heads_path.is_file() or not all(p.is_file() for p in req_files):
        return False, None, None, None, float("inf")

    heads = joblib.load(heads_path)
    oof_logits = np.full(len(bus_meta), np.nan, dtype=np.float64)
    for k in range(1, 6):
        sp = splits_df[splits_df["fold"] == k]
        te_m = bus_meta["image_id"].isin(set(sp[sp["split"] == "test"]["image_id"])).to_numpy()
        sc, clf = heads[k]
        oof_logits[te_m] = clf.decision_function(sc.transform(bus_x[te_m]))
    assert np.isfinite(oof_logits).all()

    bus_img = bus_meta[["image_id", "patient_id", "label"]].copy()
    bus_img["logit"] = oof_logits
    bus_pat = patient_mean_logit(bus_img)

    ext_pats: dict[str, pd.DataFrame] = {}
    for cn in ["BrEaST", "BUSI-WHU"]:
        cm = (man_df["cohort"] == cn).to_numpy()
        cmeta = man_df.loc[cm, ["image_id", "patient_id", "label"]].copy().reset_index(drop=True)
        cx = feats[cm]
        cmeta["logit"] = np.mean([clf.decision_function(sc.transform(cx)) for sc, clf in heads.values()], axis=0)
        ext_pats[cn] = patient_mean_logit(cmeta)

    max_diff = 0.0
    for recomputed, csv_p in [
        (bus_pat, pred_dir / "imagenet_vit_lp_busbra_patient.csv"),
        (ext_pats["BrEaST"], pred_dir / "imagenet_vit_lp_breast_patient.csv"),
        (ext_pats["BUSI-WHU"], pred_dir / "imagenet_vit_lp_whu_patient.csv"),
    ]:
        saved_df = pd.read_csv(csv_p)
        r_cmp = recomputed.copy()
        s_cmp = saved_df.copy()
        r_cmp["patient_id"] = r_cmp["patient_id"].astype(str)
        s_cmp["patient_id"] = s_cmp["patient_id"].astype(str)
        m = r_cmp.merge(s_cmp, on="patient_id", suffixes=("_new", "_old"))
        if len(m) != len(r_cmp) or len(m) != len(s_cmp):
            return False, None, None, None, float("inf")
        diff = float(np.max(np.abs(m["logit_new"].to_numpy() - m["logit_old"].to_numpy())))
        max_diff = max(max_diff, diff)

    return (max_diff < 1e-12), heads, oof_logits, ext_pats, max_diff


def run_lp(man_df: pd.DataFrame, splits_df: pd.DataFrame, device: torch.device) -> tuple[dict, dict, nn.Module]:
    t0 = time.time()
    eval_tf = build_pil_tf(224, mode="stretch", train=False)
    enc = load_imagenet_vit_encoder(device=device)

    ds_all = FlexImageDataset(man_df, eval_tf, mode="whole")
    loader = DataLoader(ds_all, batch_size=64, shuffle=False, num_workers=0)
    chunks = []
    with torch.no_grad():
        for b in loader:
            chunks.append(enc(b["image"].to(device)).detach().cpu().numpy().astype(np.float64))
    feats = np.concatenate(chunks, axis=0)

    bus_m = (man_df["cohort"] == "BUS-BRA").to_numpy()
    bus_meta = man_df.loc[bus_m].reset_index(drop=True)
    bus_x = feats[bus_m]

    ckpt_dir = OUT_DIR / "checkpoints/imagenet_vit_lp"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    heads_path = ckpt_dir / "heads_5fold.joblib"
    pred_dir = OUT_DIR / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    verified, heads, oof_logits, ext_pats, max_diff = _verify_existing_lp_predictions(
        heads_path, pred_dir, bus_meta, bus_x, man_df, feats, splits_df
    )
    if verified and heads is not None and oof_logits is not None and ext_pats is not None:
        print(f"  [ImageNet-ViT-LP] Verified & reused locked heads_5fold.joblib (max_abs_diff={max_diff:.2e} < 1e-12)", flush=True)
        bus_img = bus_meta[["image_id", "patient_id", "label"]].copy()
        bus_img["logit"] = oof_logits
        bus_pat = patient_mean_logit(bus_img)
    else:
        print(f"  [ImageNet-ViT-LP] Training pure-public BUS-BRA 5-fold LP (verify diff={max_diff})...", flush=True)
        oof_logits = np.full(len(bus_meta), np.nan, dtype=np.float64)
        heads = {}
        for k in range(1, 6):
            sp = splits_df[splits_df["fold"] == k]
            tr_m = bus_meta["image_id"].isin(set(sp[sp["split"] == "train"]["image_id"])).to_numpy()
            va_m = bus_meta["image_id"].isin(set(sp[sp["split"] == "valid"]["image_id"])).to_numpy()
            te_m = bus_meta["image_id"].isin(set(sp[sp["split"] == "test"]["image_id"])).to_numpy()

            sc = StandardScaler().fit(bus_x[tr_m])
            xt, xv = sc.transform(bus_x[tr_m]), sc.transform(bus_x[va_m])
            nt = bus_meta.loc[tr_m].groupby("patient_id")["image_id"].transform("count").to_numpy()
            sw = 1.0 / nt
            sw *= len(sw) / sw.sum()
            y_tr = bus_meta.loc[tr_m, "label"].to_numpy()

            best_auc, best_clf = -1.0, None
            for c_val in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
                clf = LogisticRegression(C=c_val, solver="lbfgs", tol=1e-6, max_iter=5000, random_state=SEED)
                clf.fit(xt, y_tr, sample_weight=sw)
                va_sub = bus_meta.loc[va_m, ["patient_id", "label"]].copy()
                va_sub["z"] = clf.decision_function(xv)
                va_pat = va_sub.groupby("patient_id", as_index=False).agg(label=("label", "first"), z=("z", "mean"))
                auc_v = float(roc_auc_score(va_pat["label"], va_pat["z"]))
                if auc_v > best_auc + 1e-9:
                    best_auc, best_clf = auc_v, clf
            assert best_clf is not None
            oof_logits[te_m] = best_clf.decision_function(sc.transform(bus_x[te_m]))
            heads[k] = (sc, best_clf)

        joblib.dump(heads, heads_path)
        bus_img = bus_meta[["image_id", "patient_id", "label"]].copy()
        bus_img["logit"] = oof_logits
        bus_pat = patient_mean_logit(bus_img)
        bus_pat.to_csv(pred_dir / "imagenet_vit_lp_busbra_patient.csv", index=False)

        ext_pats = {}
        for cn, tag in [("BrEaST", "breast"), ("BUSI-WHU", "whu")]:
            cm = (man_df["cohort"] == cn).to_numpy()
            cmeta = man_df.loc[cm, ["image_id", "patient_id", "label"]].copy().reset_index(drop=True)
            cx = feats[cm]
            z_ext = np.mean([clf.decision_function(sc.transform(cx)) for sc, clf in heads.values()], axis=0)
            cmeta["logit"] = z_ext
            cpat = patient_mean_logit(cmeta)
            cpat.to_csv(pred_dir / f"imagenet_vit_lp_{tag}_patient.csv", index=False)
            ext_pats[cn] = cpat
        max_diff = 0.0

    (ckpt_dir / "SHA256SUMS.txt").write_text(f"{sha256_file(heads_path)}  heads_5fold.joblib\n", encoding="utf-8")

    def lp_predict_from_loader(ldr: DataLoader) -> tuple[pd.DataFrame, pd.DataFrame]:
        f_chunks, iids, pids, labs = [], [], [], []
        with torch.no_grad():
            for b in ldr:
                f_chunks.append(enc(b["image"].to(device)).detach().cpu().numpy().astype(np.float64))
                iids.extend(b["image_id"])
                pids.extend(b["patient_id"])
                labs.extend(b["label"].numpy().tolist())
        x_f = np.concatenate(f_chunks, axis=0)
        z_f = np.mean([clf.decision_function(sc.transform(x_f)) for sc, clf in heads.values()], axis=0)
        df_i = pd.DataFrame({"image_id": [str(a) for a in iids], "patient_id": [str(a) for a in pids], "label": labs, "logit": z_f})
        df_i["prob"] = 1.0 / (1.0 + np.exp(-np.clip(z_f, -40.0, 40.0)))
        return df_i, patient_mean_logit(df_i)

    # Mode B counterfactuals (whole, background, bbox_fill, shape, shape_inv) on BrEaST & BUSI-WHU
    mode_b: dict[str, dict[str, float]] = {}
    mode_b_dfs: list[pd.DataFrame] = []
    for cn in ["BrEaST", "BUSI-WHU"]:
        sub = man_df[man_df["cohort"] == cn].reset_index(drop=True)
        mode_b[cn] = {}
        for mode in MODE_B_LIST:
            ldr = DataLoader(FlexImageDataset(sub, eval_tf, mode=mode), batch_size=64, shuffle=False, num_workers=0)
            _, cpat = lp_predict_from_loader(ldr)
            mode_b[cn][mode] = float(roc_auc_score(cpat["label"], cpat["logit"]))
            cpat_out = cpat.copy()
            cpat_out["model"] = "ImageNet-ViT-B16-LP"
            cpat_out["cohort"] = cn
            cpat_out["mode"] = mode
            mode_b_dfs.append(cpat_out)
    pd.concat(mode_b_dfs, ignore_index=True).to_csv(pred_dir / "imagenet_vit_lp_mode_b_patient.csv", index=False)

    # Synthetic Console-UI stress test on BrEaST & BUSI-WHU
    syn_ui = eval_synthetic_console_ui_suite(
        lp_predict_from_loader, man_df, eval_tf, device, is_lp=True, is_pil=True, cohorts=["BrEaST", "BUSI-WHU"]
    )

    # Padding-free Pure-Public Dataset-ID Probing (whole 3-cohort + tight-ROI 3-cohort; 768-D pooled CLS token)
    enc_adapter = _PooledEncoderAdapter(enc).eval()
    f3w, p3w = extract_penultimate_patient_feats(enc_adapter, man_df, eval_tf, device, mode="whole")
    did_3c = run_dataset_id_probe(f3w, p3w)
    f3r, p3r = extract_penultimate_patient_feats(enc_adapter, man_df, eval_tf, device, mode="roi_tight")
    did_roi = run_dataset_id_probe(f3r, p3r)

    res = {
        "model": "ImageNet-ViT-B16-LP",
        "elapsed_sec": round(time.time() - t0, 1),
        "heads_reused_verified": bool(verified),
        "heads_verify_max_abs_diff": float(max_diff),
        "busbra_oof_auroc": float(roc_auc_score(bus_pat["label"], bus_pat["logit"])),
        "whu_auroc": float(roc_auc_score(ext_pats["BUSI-WHU"]["label"], ext_pats["BUSI-WHU"]["logit"])),
        "breast_suite": eval_breast_clinical_suite(ext_pats["BrEaST"]),
        "mode_b": mode_b,
        "synthetic_console_ui": syn_ui,
        "dataset_id_padfree_whole3c": did_3c,
        "dataset_id_padfree_roi3c": did_roi,
    }
    print(
        f"[P0-1 ImageNet-ViT-LP] OOF={res['busbra_oof_auroc']:.3f} | BrEaST={res['breast_suite']['overall_auroc']:.3f} | "
        f"WHU={res['whu_auroc']:.3f} | SynUI_BrEaST_dAUC={syn_ui['BrEaST']['delta_auroc']:+.4f} | "
        f"DataID_Whole={did_3c['dataset_id_macro_auroc']:.4f} | DataID_ROI={did_roi['dataset_id_macro_auroc']:.4f}",
        flush=True,
    )
    return res, heads, enc


def run_lora(man_df: pd.DataFrame, splits_df: pd.DataFrame, device: torch.device) -> tuple[dict, list[nn.Module]]:
    t0 = time.time()
    train_tf = build_pil_tf(224, mode="stretch", train=True)
    eval_tf = build_pil_tf(224, mode="stretch", train=False)

    bus_df = man_df[man_df["cohort"] == "BUS-BRA"].copy().reset_index(drop=True)
    pil_cache = {str(p): Image.open(str(p)).convert("RGB") for p in bus_df["image_path"].unique()}

    ckpt_root = OUT_DIR / "checkpoints/imagenet_vit_lora"
    pred_dir = OUT_DIR / "predictions"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    oof_frames = []
    fold_models: list[nn.Module] = []
    ckpt_hashes = {}
    oof_fold_map: dict[str, int] = {}

    for k in range(1, 6):
        tf_s = time.time()
        set_all_seeds(SEED + 100 + k)
        sp_k = splits_df[splits_df["fold"] == k]
        tr_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "train"]["image_id"]))].reset_index(drop=True)
        va_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "valid"]["image_id"]))].reset_index(drop=True)
        te_df = bus_df[bus_df["image_id"].isin(set(sp_k[sp_k["split"] == "test"]["image_id"]))].reset_index(drop=True)
        for pid in te_df["patient_id"].astype(str).unique():
            oof_fold_map[pid] = k

        va_loader = DataLoader(FlexImageDataset(va_df, eval_tf, pil_cache=pil_cache), batch_size=64, shuffle=False, num_workers=0)
        te_loader = DataLoader(FlexImageDataset(te_df, eval_tf, pil_cache=pil_cache), batch_size=64, shuffle=False, num_workers=0)

        fdir = ckpt_root / f"fold{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        sp_path = fdir / "lora_state.pt"
        model = ImageNetViTLoRAClassifier(target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05).to(device)

        if sp_path.exists():
            saved = torch.load(sp_path, map_location="cpu", weights_only=False)
            model.load_trainable_state_dict(saved["trainable_state_dict"])
            best_ep, best_auc = saved["meta"]["best_epoch"], saved["meta"]["valid_auc"]
            print(f"  [ImageNet-ViT-LoRA Fold {k}] Resumed (best_ep={best_ep}, valid_AUC={best_auc:.4f})", flush=True)
        else:
            tr_loader = DataLoader(FlexImageDataset(tr_df, train_tf, pil_cache=pil_cache), batch_size=32, shuffle=True, num_workers=0)
            trainable = [p for p in model.parameters() if p.requires_grad]
            y_tr = tr_df["label"].to_numpy()
            pos_w = torch.tensor([max(1, int((y_tr == 0).sum())) / max(1, int(y_tr.sum()))], device=device, dtype=torch.float32)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=1e-2)
            max_epochs = 25
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)

            best_auc, best_state, best_ep, stale, patience = -1.0, None, 0, 0, 6
            for ep in range(1, max_epochs + 1):
                model.train()
                for b in tr_loader:
                    x, y = b["image"].to(device), b["label"].float().to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(x), y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                sched.step()
                va_pat = patient_mean_logit(infer_model_logits(model, va_loader, device))
                va_auc = float(roc_auc_score(va_pat["label"], va_pat["logit"]))
                if va_auc > best_auc + 1e-6:
                    best_auc, best_ep, best_state, stale = va_auc, ep, model.trainable_state_dict(), 0
                else:
                    stale += 1
                    if stale >= patience:
                        break
            assert best_state is not None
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
            f"  [ImageNet-ViT-LoRA Fold {k}] best_ep={best_ep:2d} | valid_AUC={best_auc:.4f} | "
            f"test_AUC={roc_auc_score(te_pat['label'], te_pat['logit']):.4f} ({time.time()-tf_s:.1f}s)",
            flush=True,
        )

    (ckpt_root / "SHA256SUMS.txt").write_text("\n".join(f"{h}  {f}/lora_state.pt" for f, h in ckpt_hashes.items()) + "\n", encoding="utf-8")

    oof_img = pd.concat(oof_frames, ignore_index=True).sort_values("image_id").reset_index(drop=True)
    oof_pat = patient_mean_logit(oof_img)
    oof_pat.to_csv(pred_dir / "imagenet_vit_lora_busbra_patient.csv", index=False)

    ext_pats = {}
    for cn, tag in [("BrEaST", "breast"), ("BUSI-WHU", "whu")]:
        sub = man_df[man_df["cohort"] == cn].reset_index(drop=True)
        ldr = DataLoader(FlexImageDataset(sub, eval_tf, mode="whole"), batch_size=64, shuffle=False, num_workers=0)
        _, cpat = infer_ensemble_logits(fold_models, ldr, device)
        cpat.to_csv(pred_dir / f"imagenet_vit_lora_{tag}_patient.csv", index=False)
        ext_pats[cn] = cpat

    # Mode B counterfactuals (whole, background, bbox_fill, shape, shape_inv)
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
            cpat_out["model"] = "ImageNet-ViT-B16-LoRA"
            cpat_out["cohort"] = cn
            cpat_out["mode"] = mode
            mode_b_dfs.append(cpat_out)
    pd.concat(mode_b_dfs, ignore_index=True).to_csv(pred_dir / "imagenet_vit_lora_mode_b_patient.csv", index=False)

    # Synthetic Console-UI stress test on BrEaST & BUSI-WHU
    syn_ui = eval_synthetic_console_ui_suite(
        fold_models, man_df, eval_tf, device, is_lp=False, is_pil=True, cohorts=["BrEaST", "BUSI-WHU"]
    )

    # Padding-free Pure-Public Dataset-ID Probing (strictly OOS across folds)
    f3w, p3w = extract_penultimate_patient_feats(fold_models, man_df, eval_tf, device, mode="whole", oof_fold_map=oof_fold_map)
    did_3c = run_dataset_id_probe(f3w, p3w)
    f3r, p3r = extract_penultimate_patient_feats(fold_models, man_df, eval_tf, device, mode="roi_tight", oof_fold_map=oof_fold_map)
    did_roi = run_dataset_id_probe(f3r, p3r)

    res = {
        "model": "ImageNet-ViT-B16-LoRA",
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
        f"[P0-1 ImageNet-ViT-LoRA] OOF={res['busbra_oof_auroc']:.3f} | BrEaST={res['breast_suite']['overall_auroc']:.3f} | "
        f"WHU={res['whu_auroc']:.3f} | SynUI_BrEaST_dAUC={syn_ui['BrEaST']['delta_auroc']:+.4f} | "
        f"DataID_Whole={did_3c['dataset_id_macro_auroc']:.4f} | DataID_ROI={did_roi['dataset_id_macro_auroc']:.4f}",
        flush=True,
    )
    return res, fold_models


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    set_all_seeds(SEED)
    man_df = load_pure_public_manifest()
    splits_df = pd.read_csv(V1_OUT / "predictions/busbra_patient_safe_splits.csv")
    lp_only = "--lp-only" in sys.argv[1:]

    res_lp, _, enc_lp = run_lp(man_df, splits_df, device)
    del enc_lp
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()

    sum_path = OUT_DIR / "p0_1_imagenet_vit_summary.json"
    if lp_only and sum_path.is_file():
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        summary["ImageNet_ViT_LP"] = res_lp
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[P0-1] Refreshed ImageNet-ViT-LP summary (768-D pooled CLS Dataset-ID) while preserving locked LoRA.", flush=True)
        return 0

    res_lora, lora_models = run_lora(man_df, splits_df, device)
    del lora_models
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()

    summary = {"ImageNet_ViT_LP": res_lp, "ImageNet_ViT_LoRA": res_lora}
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[P0-1] Saved complete pure-public ImageNet ViT-B/16 LP + LoRA control summary.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
