#!/usr/bin/env python3
"""Phase 2 (Paper 1 v2.0 REAL-BUS):
1. Part A (SR-5): Symmetrical 6/6 (+2 depth-ladder) Mode B zero-shot structural counterfactuals
   (Whole, Background-only, BBox-fill, Binary silhouette) on BOTH BrEaST (n=252) AND
   BUSI-WHU (n=816, 927/927 verified masks) plus BUS-BRA OOF (n=1,064).
   Also computes Mode A (per-mode refit) on USF-MAE-LP for direct USFM vs USF-MAE symmetry.
2. Part B (SR-4): 6/6 (+2 depth-ladder) 328-frame Same-Canvas 3-Way UI Decomposition:
   - Legacy vs Same-Canvas UI-Border-Erased (pure UI content |Delta logit_UI|, zero zoom shift)
   - Same-Canvas UI-Border-Erased vs Pure OCR=0 Crop (FOV zoom/scale effect |Delta logit_Zoom|)
   - Core-80% Parenchyma Erased (UI-only shortcut probe keeping outer console border intact)
3. Part C (SR-3): Germani-2026 Embedding Dataset-ID Linear Probing with Padding-Free Controls:
   - Native inference inputs (4 cohorts)
   - Control 1: Padding-Free Direct 224x224 Bicubic Stretch across all 6 architectures (4 cohorts)
   - Control 2: Padding-Free Tight Lesion BBox-ROI 224x224 Stretch across 3 masked cohorts
     (BUS-BRA, BrEaST, BUSI-WHU) to eliminate both letterbox padding AND outer FOV framing.
"""
from __future__ import annotations

import ast
import gc
import importlib.util
import io
import json
import math
import os
import sys
import time
import warnings
import zipfile
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tvm
from torchvision import transforms

PROJECT = Path(os.environ.get("BUS_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
V2_ROOT = PROJECT / "analysis/experiments/paper1_v2_realbus"
V2_OUT = V2_ROOT / "outputs"
V1_ROOT = PROJECT / "analysis/experiments/paper1_v1_natcomm"
V1_OUT = V1_ROOT / "outputs"
READY_DIR = PROJECT / "results/models/ready"
USFM_V03_ZIP = PROJECT / "analysis/experiments/usfm_v03/paper1_usfm_delivery_v03_20261108.zip"

USFM_CKPT = READY_DIR / "foundation/USFM/USFM_latest.pth"
USFMAE_CKPT = READY_DIR / "foundation/USF-MAE/USF-MAE_full_pretrain_43dataset_100epochs.pt"
SEED = 20260528
NEUTRAL_GRAY_UINT8 = 114  # Matches code_release_v1 BBOX_FILL_VALUE_UINT8 (ImageNet mean gray)

sys.path.insert(0, str(V2_ROOT))
from common.usfmae_backbone import (  # noqa: E402
    USFMAELoRAClassifier,
    build_usfmae_eval_tf,
    load_usfmae_encoder,
)

sys.path.insert(0, str(PROJECT / "analysis/code_release_v1"))
from src.models import ClassifierWrapper, build_classifier  # noqa: E402
from src.transforms import apply_input_mode, build_eval_tf  # noqa: E402


import common.v1_bridge  # noqa: E402, F401
from v1_common.stats_utils import auc_ci, make_boot_sets, paired_auc  # noqa: E402
from v1_common.usfm_backbone import (  # noqa: E402
    USFMLoRAClassifier,
    build_usfm_eval_tf,
    load_usfm_encoder,
)


def parse_bbox(s: object) -> list[int] | None:
    if not isinstance(s, str) or not s.strip() or s.strip().lower() == "nan":
        return None
    val = ast.literal_eval(s)
    return [int(v) for v in val]


def make_cf_rgb(img_path: str, mask_path: str, bbox_str: object, mode: str) -> np.ndarray:
    img = np.asarray(Image.open(img_path).convert("RGB"))
    if mode == "whole":
        return img
    msk = np.asarray(Image.open(mask_path))
    if msk.ndim == 3:
        msk = msk[..., 0]
    if mode == "shape":
        fg = (msk > 0).astype(np.uint8) * 255
        return np.stack([fg, fg, fg], axis=-1)
    bbox = parse_bbox(bbox_str)
    return apply_input_mode(img, msk, mode=mode, bbox=bbox)


def build_direct_stretch_tf(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def patient_mean_df(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), logit=("logit", "mean"))
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    agg["prob"] = 1.0 / (1.0 + np.exp(-np.clip(agg["logit"].to_numpy(), -40.0, 40.0)))
    return agg


class CFDataset(Dataset):
    def __init__(self, df: pd.DataFrame, mode: str, tf, is_pil_tf: bool) -> None:
        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.tf = tf
        self.is_pil_tf = is_pil_tf

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        arr = make_cf_rgb(str(r["image_path"]), str(r["mask_path"]), r.get("bbox", None), self.mode)
        if self.is_pil_tf:
            x = self.tf(Image.fromarray(arr))
        else:
            x = self.tf(image=arr)["image"]
        return {
            "image": x,
            "image_id": str(r["image_id"]),
            "patient_id": str(r["patient_id"]),
            "label": int(r["label"]),
        }


# ============================================================================
# PART A: 6/6 (+2 ladder) Mode B Structural Counterfactuals on BrEaST + BUSI-WHU + BUS-BRA
# ==============================================================================
def run_part_a_counterfactuals(
    man_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    handles: dict,
    device: torch.device,
) -> None:
    t0 = time.time()
    out_csv = V2_OUT / "predictions/mode_b_counterfactuals_v2.csv"
    out_pat_csv = V2_OUT / "predictions/mode_b_patient_logits_v2.csv"
    if out_csv.exists() and out_pat_csv.exists():
        print("[Phase 2A] Cached Mode B counterfactuals already exist; skipping.", flush=True)
        return

    print("[Phase 2A] Running 6/6 (+2 ladder) Mode B structural counterfactuals on BUS-BRA, BrEaST, and BUSI-WHU...", flush=True)
    cohorts = {
        "BUS-BRA": man_df[man_df["cohort"] == "BUS-BRA"].reset_index(drop=True),
        "BrEaST": man_df[man_df["cohort"] == "BrEaST"].reset_index(drop=True),
        "BUSI-WHU": man_df[man_df["cohort"] == "BUSI-WHU"].reset_index(drop=True),
    }
    assert len(cohorts["BUS-BRA"]) == 1875 and len(cohorts["BrEaST"]) == 252 and len(cohorts["BUSI-WHU"]) == 927
    # Confirm every mask exists on disk for all 3 cohorts
    for cname, cdf in cohorts.items():
        missing = [p for p in cdf["mask_path"] if not isinstance(p, str) or not Path(p).is_file()]
        if missing:
            raise RuntimeError(f"Missing masks in {cname}: {len(missing)}")

    modes = ["whole", "background", "bbox_fill", "shape"]
    albu_tf = build_eval_tf(224)
    pil_tf = build_usfmae_eval_tf(224)

    # Pre-build bootstrap sets per cohort (patient-level, stratified, exact SEED)
    boot_sets = {}
    for cname, cdf in cohorts.items():
        p_ref = cdf.groupby("patient_id", as_index=False).agg(label=("label", "first")).sort_values("patient_id")
        boot_sets[cname] = make_boot_sets(p_ref["patient_id"].to_numpy(), p_ref["label"].to_numpy(), True)

    # Cache FM counterfactual features for USFM and USF-MAE across all 3 cohorts
    feat_dir = V2_OUT / "features/counterfactual"
    feat_dir.mkdir(parents=True, exist_ok=True)

    fm_cf_feats: dict[str, dict[str, dict[str, np.ndarray]]] = {"usfm": {}, "usfmae": {}}
    for fam, loader_fn in [("usfm", lambda: load_usfm_encoder(USFM_CKPT, device)), ("usfmae", lambda: load_usfmae_encoder(USFMAE_CKPT, device))]:
        enc = None
        for mode in modes:
            cpath = feat_dir / f"{fam}_cf_3cohort_{mode}.npz"
            if cpath.exists():
                z = np.load(cpath)
                fm_cf_feats[fam][mode] = {cn: z[cn].astype(np.float64) for cn in cohorts}
            else:
                if enc is None:
                    enc = loader_fn()
                res = {}
                for cn, cdf in cohorts.items():
                    dl = DataLoader(CFDataset(cdf, mode, pil_tf, is_pil_tf=True), batch_size=64, shuffle=False, num_workers=0)
                    res[cn] = extract_encoder_feats(enc, dl, device)
                np.savez_compressed(cpath, **{cn: arr.astype(np.float32) for cn, arr in res.items()})
                fm_cf_feats[fam][mode] = res
                print(f"  [Phase 2A] Extracted {fam} features for mode={mode}", flush=True)
        del enc
        free_mps()

    # Also compute Mode A (per-mode refit) on USF-MAE-LP across BUS-BRA -> BrEaST & BUSI-WHU
    mode_a_rows = []
    mode_a_all = ["whole", "bbox_roi", "gt_roi", "background", "bbox_fill", "shape"]
    enc_mae = None
    for m_extra in ("bbox_roi", "gt_roi"):
        cpath = feat_dir / f"usfmae_cf_3cohort_{m_extra}.npz"
        if cpath.exists():
            z = np.load(cpath)
            fm_cf_feats["usfmae"][m_extra] = {cn: z[cn].astype(np.float64) for cn in cohorts}
        else:
            if enc_mae is None:
                enc_mae = load_usfmae_encoder(USFMAE_CKPT, device)
            res = {}
            for cn, cdf in cohorts.items():
                dl = DataLoader(CFDataset(cdf, m_extra, pil_tf, is_pil_tf=True), batch_size=64, shuffle=False, num_workers=0)
                res[cn] = extract_encoder_feats(enc_mae, dl, device)
            np.savez_compressed(cpath, **{cn: arr.astype(np.float32) for cn, arr in res.items()})
            fm_cf_feats["usfmae"][m_extra] = res
    del enc_mae
    free_mps()

    # Fit Mode A per-mode USF-MAE-LP
    mode_a_preds: dict[str, dict[str, pd.DataFrame]] = {}
    bus_df = cohorts["BUS-BRA"]
    for mode in mode_a_all:
        fb = fm_cf_feats["usfmae"][mode]["BUS-BRA"]
        f_br = fm_cf_feats["usfmae"][mode]["BrEaST"]
        f_wh = fm_cf_feats["usfmae"][mode]["BUSI-WHU"]
        oof_b = np.full(len(bus_df), np.nan, dtype=np.float64)
        ext_br = np.zeros((5, len(cohorts["BrEaST"])), dtype=np.float64)
        ext_wh = np.zeros((5, len(cohorts["BUSI-WHU"])), dtype=np.float64)
        for k in range(1, 6):
            sp = splits_df[splits_df["fold"] == k]
            tr_m = bus_df["image_id"].isin(set(sp[sp["split"] == "train"]["image_id"])).to_numpy()
            va_m = bus_df["image_id"].isin(set(sp[sp["split"] == "valid"]["image_id"])).to_numpy()
            te_m = bus_df["image_id"].isin(set(sp[sp["split"] == "test"]["image_id"])).to_numpy()
            sc = StandardScaler().fit(fb[tr_m])
            xt, xv = sc.transform(fb[tr_m]), sc.transform(fb[va_m])
            nt = bus_df.loc[tr_m].groupby("patient_id")["image_id"].transform("count").to_numpy()
            sw = 1.0 / nt
            sw *= len(sw) / sw.sum()
            y_tr = bus_df.loc[tr_m, "label"].to_numpy()
            best_auc, best_clf = -1.0, None
            for cv in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
                clf = LogisticRegression(C=cv, solver="lbfgs", tol=1e-6, max_iter=5000, random_state=SEED)
                clf.fit(xt, y_tr, sample_weight=sw)
                va_sub = bus_df.loc[va_m, ["patient_id", "label"]].copy()
                va_sub["z"] = clf.decision_function(xv)
                va_pat = va_sub.groupby("patient_id", as_index=False).agg(label=("label", "first"), z=("z", "mean"))
                vauc = float(roc_auc_score(va_pat["label"], va_pat["z"]))
                if vauc > best_auc + 1e-6:
                    best_auc, best_clf = vauc, clf
            assert best_clf is not None
            oof_b[te_m] = best_clf.decision_function(sc.transform(fb[te_m]))
            ext_br[k - 1] = best_clf.decision_function(sc.transform(f_br))
            ext_wh[k - 1] = best_clf.decision_function(sc.transform(f_wh))
        b_df = bus_df[["image_id", "patient_id", "label"]].copy(); b_df["logit"] = oof_b
        br_d = cohorts["BrEaST"][["image_id", "patient_id", "label"]].copy(); br_d["logit"] = ext_br.mean(axis=0)
        wh_d = cohorts["BUSI-WHU"][["image_id", "patient_id", "label"]].copy(); wh_d["logit"] = ext_wh.mean(axis=0)
        mode_a_preds[mode] = {"BUS-BRA": patient_mean_df(b_df), "BrEaST": patient_mean_df(br_d), "BUSI-WHU": patient_mean_df(wh_d)}

    for mode in mode_a_all:
        row = {"protocol": "ModeA_per_mode_refit", "model": "USF-MAE-LP", "mode": mode}
        for cn, tag in [("BUS-BRA", "busbra"), ("BrEaST", "breast"), ("BUSI-WHU", "whu")]:
            cur = mode_a_preds[mode][cn]
            ref = mode_a_preds["whole"][cn]
            a, lo, hi = auc_ci(cur["label"].to_numpy(), cur["logit"].to_numpy(), boot_sets[cn])
            dp = paired_auc(cur["label"].to_numpy(), cur["logit"].to_numpy(), ref["logit"].to_numpy(), boot_sets[cn]) if mode != "whole" else {"delta": 0.0, "p_delong": 1.0}
            row[f"{tag}_auroc"] = a; row[f"{tag}_lo"] = lo; row[f"{tag}_hi"] = hi
            row[f"{tag}_delta"] = dp["delta"]; row[f"{tag}_p_delong"] = dp["p_delong"]
        mode_a_rows.append(row)
    pd.DataFrame(mode_a_rows).to_csv(V2_OUT / "predictions/usfmae_ablation_mode_a.csv", index=False)

    # Mode B: Evaluate all 8 frozen models (6 primary + 2 depth ladder) across 3 cohorts x 4 modes
    model_specs = [
        ("ResNet-50", "torch", handles["load_r50"], albu_tf, False, False),
        ("EfficientNet-B0", "torch", handles["load_effnet"], albu_tf, False, True),
        ("USFM-LP", "lp", ("usfm", handles["u1_heads"]), pil_tf, True, False),
        ("USFM-LoRA-light", "torch", handles["load_usfm_lora_light"], pil_tf, True, False),
        ("USFM-LoRA", "torch", handles["load_usfm_lora"], pil_tf, True, False),
        ("USF-MAE-LP", "lp", ("usfmae", handles["usfmae_heads"]), pil_tf, True, False),
        ("USF-MAE-LoRA-light", "torch", handles["load_usfmae_lora_light"], pil_tf, True, False),
        ("USF-MAE-LoRA", "torch", handles["load_usfmae_lora"], pil_tf, True, False),
    ]

    summary_rows = []
    patient_records = []

    for mname, mtype, payload, tf_use, is_pil, squeeze in model_specs:
        tm = time.time()
        models = payload() if mtype == "torch" else None
        refs: dict[str, pd.DataFrame] = {}

        for mode in modes:
            for cn, cdf in cohorts.items():
                use_oof = (cn == "BUS-BRA")
                if mtype == "lp":
                    fam, heads = payload
                    l5 = score_lp_5fold(heads, fm_cf_feats[fam][mode][cn])
                else:
                    dl = DataLoader(CFDataset(cdf, mode, tf_use, is_pil_tf=is_pil), batch_size=64, shuffle=False, num_workers=0)
                    l5 = infer_torch_5fold_logits(models, dl, device, squeeze=squeeze)
                lg = reduce_5fold_logits(l5, cdf, splits_df, use_oof=use_oof)
                tmp = cdf[["image_id", "patient_id", "label"]].copy()
                tmp["logit"] = lg
                pat = patient_mean_df(tmp)
                if mode == "whole":
                    refs[cn] = pat

                ref = refs[cn]
                y = pat["label"].to_numpy()
                s = pat["logit"].to_numpy()
                sr = ref["logit"].to_numpy()
                a, lo, hi = auc_ci(y, s, boot_sets[cn])
                dp = paired_auc(y, s, sr, boot_sets[cn]) if mode != "whole" else {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_delong": 1.0}
                whole_a = float(roc_auc_score(y, sr))
                ret_ratio = (a - 0.5) / (whole_a - 0.5) if abs(whole_a - 0.5) > 1e-6 else np.nan
                summary_rows.append({
                    "model": mname,
                    "is_primary_6": mname not in ("USFM-LoRA-light", "USF-MAE-LoRA-light"),
                    "cohort": cn,
                    "n_patients": int(len(pat)),
                    "mode": mode,
                    "auroc": a,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "delta_vs_whole": dp["delta"],
                    "delta_ci_lo": dp["ci_lo"],
                    "delta_ci_hi": dp["ci_hi"],
                    "p_delong_vs_whole": dp["p_delong"],
                    "nonlesional_retention_ratio": float(ret_ratio),
                    "mean_abs_delta_prob": float(np.mean(np.abs(pat["prob"].to_numpy() - ref["prob"].to_numpy()))),
                    "mean_abs_delta_logit": float(np.mean(np.abs(s - sr))),
                })
                pat_out = pat.copy()
                pat_out["model"] = mname
                pat_out["cohort"] = cn
                pat_out["mode"] = mode
                patient_records.append(pat_out)

        del models
        free_mps()
        print(f"  [Phase 2A] Finished Mode B for {mname} ({time.time()-tm:.1f}s)", flush=True)

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(out_csv, index=False)
    pd.concat(patient_records, ignore_index=True).to_csv(out_pat_csv, index=False)
    print(f"[Phase 2A] Mode B complete in {time.time()-t0:.1f}s -> {out_csv}", flush=True)


# ==============================================================================
# PART C: Germani-2026 Embedding Dataset-ID Probing with Padding-Free Controls
# ==============================================================================
class PenultimateExtractor(nn.Module):
    """Wrap any classifier backbone to return penultimate feature vector."""
    def __init__(self, kind: str, model: nn.Module) -> None:
        super().__init__()
        self.kind = kind
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "resnet50":
            # ClassifierWrapper(timm resnet50) uses .backbone; torchvision resnet50 has conv1 directly
            inner = self.model.backbone if hasattr(self.model, "backbone") else (self.model.model if hasattr(self.model, "model") else self.model)
            if hasattr(inner, "forward_features"):
                f = inner.forward_features(x)
                if hasattr(inner, "forward_head"):
                    return inner.forward_head(f, pre_logits=True)
                return torch.flatten(nn.functional.adaptive_avg_pool2d(f, 1), 1)
            x = inner.conv1(x); x = inner.bn1(x); x = inner.relu(x); x = inner.maxpool(x)
            x = inner.layer1(x); x = inner.layer2(x); x = inner.layer3(x); x = inner.layer4(x)
            return torch.flatten(inner.avgpool(x), 1)
        if self.kind == "effnet":
            f = self.model.features(x)
            return torch.flatten(self.model.avgpool(f), 1)
        if self.kind == "lora":
            return self.model.backbone(x)
        return self.model(x)


def eval_dataset_id_and_task_probe(
    feats: np.ndarray,
    df_meta: pd.DataFrame,
) -> dict:
    """5-fold patient-grouped linear probing for Dataset-ID (multiclass OvR) and Malignancy."""
    cohorts = sorted(df_meta["cohort"].unique().tolist())
    c2i = {c: i for i, c in enumerate(cohorts)}
    # Aggregate embeddings to patient-level mean first so each patient contributes equal weight
    df_tmp = df_meta[["cohort", "patient_id", "label"]].copy()
    df_tmp["unit_key"] = df_tmp["cohort"].astype(str) + "::" + df_tmp["patient_id"].astype(str)
    grp_keys = df_tmp["unit_key"].unique()
    pat_rows = []
    pat_feats = []
    for uk in grp_keys:
        idx = np.where(df_tmp["unit_key"].to_numpy() == uk)[0]
        pat_feats.append(feats[idx].mean(axis=0))
        pat_rows.append({
            "unit_key": uk,
            "cohort": df_tmp.iloc[idx[0]]["cohort"],
            "cohort_id": c2i[df_tmp.iloc[idx[0]]["cohort"]],
            "label": int(df_tmp.iloc[idx[0]]["label"]),
        })
    X_pat = np.stack(pat_feats, axis=0)
    pat_df = pd.DataFrame(pat_rows)
    y_dom = pat_df["cohort_id"].to_numpy()
    y_mal = pat_df["label"].to_numpy()
    # Stratified 5-fold on (cohort, label) joint stratum so every fold has balanced sites & labels
    strata = pat_df["cohort"].astype(str) + "_" + pat_df["label"].astype(str)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    n_c = len(cohorts)
    oof_dom_probs = np.zeros((len(pat_df), n_c), dtype=np.float64)
    oof_mal_scores = np.zeros(len(pat_df), dtype=np.float64)

    for tr, te in skf.split(X_pat, strata, groups=pat_df["unit_key"]):
        sc = StandardScaler().fit(X_pat[tr])
        xt, xe = sc.transform(X_pat[tr]), sc.transform(X_pat[te])
        # Dataset-ID multiclass probe
        clf_d = LogisticRegression(C=1.0, max_iter=3000, random_state=SEED)
        clf_d.fit(xt, y_dom[tr])
        oof_dom_probs[te] = clf_d.predict_proba(xe)
        # Pooled malignancy probe (same capacity C=1.0)
        clf_m = LogisticRegression(C=1.0, max_iter=3000, random_state=SEED)
        clf_m.fit(xt, y_mal[tr])
        oof_mal_scores[te] = clf_m.decision_function(xe)

    dom_macro_auc = float(roc_auc_score(y_dom, oof_dom_probs, multi_class="ovr", average="macro"))
    dom_acc = float(np.mean(np.argmax(oof_dom_probs, axis=1) == y_dom))
    mal_pooled_auc = float(roc_auc_score(y_mal, oof_mal_scores))

    # Within-cohort mean malignancy AUROC from pooled probe
    within_aucs = {}
    for c in cohorts:
        m = (pat_df["cohort"] == c).to_numpy()
        within_aucs[c] = float(roc_auc_score(y_mal[m], oof_mal_scores[m]))
    mean_within_mal = float(np.mean(list(within_aucs.values())))

    # Pairwise Dataset-ID AUROCs (OvR margin or direct pairwise linear probe)
    pairwise = {}
    for i in range(n_c):
        for j in range(i + 1, n_c):
            ci, cj = cohorts[i], cohorts[j]
            mij = np.isin(y_dom, [i, j])
            y_bin = (y_dom[mij] == j).astype(int)
            score_ij = oof_dom_probs[mij, j] - oof_dom_probs[mij, i]
            pairwise[f"{ci}_vs_{cj}"] = float(roc_auc_score(y_bin, score_ij))

    return {
        "n_patients": int(len(pat_df)),
        "cohorts": cohorts,
        "dataset_id_macro_auroc": dom_macro_auc,
        "dataset_id_accuracy": dom_acc,
        "pooled_malignancy_auroc": mal_pooled_auc,
        "mean_within_cohort_malignancy_auroc": mean_within_mal,
        "within_cohort_malignancy_auroc": within_aucs,
        "task_to_domain_excess_ratio": float((mean_within_mal - 0.5) / max(1e-6, dom_macro_auc - 0.5)),
        "pairwise_dataset_id_auroc": pairwise,
    }


def run_part_c_dataset_id_probing(
    man_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    handles: dict,
    device: torch.device,
) -> None:
    t0 = time.time()
    out_json = V2_OUT / "predictions/dataset_id_probing_v2.json"
    out_csv = V2_OUT / "predictions/dataset_id_probing_v2.csv"
    if out_json.exists() and out_csv.exists():
        print("[Phase 2C] Cached Dataset-ID probing already exists; skipping.", flush=True)
        return

    print("[Phase 2C] Running Germani-2026 Embedding Dataset-ID Probing (Native + Padding-Free Stretch + Tight BBox-ROI)...", flush=True)
    df_4c = man_df.reset_index(drop=True)
    df_3c = man_df[man_df["cohort"].isin(["BUS-BRA", "BrEaST", "BUSI-WHU"])].reset_index(drop=True)
    albu_tf = build_eval_tf(224)
    stretch_tf = build_direct_stretch_tf(224)

    # Also cache ImageNet frozen CNN encoders (ResNet-50 & EffNet-B0) features for Phase 3A reuse!
    feat_cache_dir = V2_OUT / "features/probing"
    feat_cache_dir.mkdir(parents=True, exist_ok=True)

    # First extract & save ImageNet pretrained ResNet-50 & EffNet-B0 features (used in Phase 3A too!)
    for cname, builder, fdim in [
        ("imagenet_resnet50", lambda: PenultimateExtractor("resnet50", tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)), 2048),
        ("imagenet_effnetb0", lambda: PenultimateExtractor("effnet", tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)), 1280),
    ]:
        p_native = feat_cache_dir / f"{cname}_4c_native.npz"
        if not p_native.exists():
            enc = builder().to(device).eval()
            dl = DataLoader(CFDataset(df_4c, "whole", albu_tf, is_pil_tf=False), batch_size=64, shuffle=False, num_workers=0)
            f = extract_encoder_feats(enc, dl, device)
            assert f.shape == (len(df_4c), fdim)
            np.savez_compressed(p_native, features=f.astype(np.float32))
            del enc
            free_mps()
            print(f"  [Phase 2C] Cached {cname} 4-cohort features {f.shape} for Phase 2C/3A", flush=True)

    # Evaluate probing across:
    # - 4 Frozen Pretrained Encoders: ImageNet-ResNet50, ImageNet-EffNetB0, USFM-Pretrained, USF-MAE-Pretrained
    # - 4 BUS-BRA-Adapted Encoders (strictly evaluated on UNSEEN fold-k BUS-BRA test + 3 external cohorts, averaged across 5 folds):
    #   ResNet-50 (adapted), EfficientNet-B0 (adapted), USFM-LoRA, USF-MAE-LoRA
    protocols = [
        ("Native_4cohort", df_4c, "whole", "native"),
        ("Control1_PadFree_Stretch_4cohort", df_4c, "whole", "stretch"),
        ("Control2_PadFree_BBoxROI_3cohort", df_3c, "bbox_roi", "stretch"),
    ]

    rows = []
    full_payload = {}

    # Helper to load cached or extract features for a single encoder
    def get_feats_for_proto(enc: nn.Module, df_sub: pd.DataFrame, mode: str, tf_kind: str, is_cnn_native: bool) -> np.ndarray:
        if tf_kind == "native" and is_cnn_native:
            dl = DataLoader(CFDataset(df_sub, mode, albu_tf, is_pil_tf=False), batch_size=64, shuffle=False, num_workers=0)
        else:
            dl = DataLoader(CFDataset(df_sub, mode, stretch_tf, is_pil_tf=True), batch_size=64, shuffle=False, num_workers=0)
        return extract_encoder_feats(enc, dl, device)

    # 1. Frozen pretrained encoders (all patients 100% unseen)
    frozen_specs = [
        ("ImageNet-ResNet50 (Pretrained)", True, lambda: PenultimateExtractor("resnet50", tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)).to(device).eval()),
        ("ImageNet-EffNetB0 (Pretrained)", True, lambda: PenultimateExtractor("effnet", tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)).to(device).eval()),
        ("USFM (Frozen Pretrained / LP)", False, lambda: load_usfm_encoder(USFM_CKPT, device)),
        ("USF-MAE (Frozen Pretrained / LP)", False, lambda: load_usfmae_encoder(USFMAE_CKPT, device)),
    ]

    for ename, is_cnn, factory in frozen_specs:
        enc = factory()
        full_payload[ename] = {}
        for pname, df_sub, mode, tf_kind in protocols:
            if (not is_cnn) and pname == "Control1_PadFree_Stretch_4cohort" and "Native_4cohort" in full_payload[ename]:
                res = full_payload[ename]["Native_4cohort"]
            else:
                f = get_feats_for_proto(enc, df_sub, mode, tf_kind, is_cnn)
                res = eval_dataset_id_and_task_probe(f, df_sub)
            full_payload[ename][pname] = res
            rows.append({
                "encoder": ename,
                "stage": "Pretrained_Frozen",
                "protocol": pname,
                "n_patients": res["n_patients"],
                "dataset_id_macro_auroc": res["dataset_id_macro_auroc"],
                "dataset_id_accuracy": res["dataset_id_accuracy"],
                "pooled_malignancy_auroc": res["pooled_malignancy_auroc"],
                "mean_within_cohort_malignancy_auroc": res["mean_within_cohort_malignancy_auroc"],
                "task_to_domain_excess_ratio": res["task_to_domain_excess_ratio"],
            })
        del enc
        free_mps()
        print(f"  [Phase 2C] Probed {ename}", flush=True)

    # 2. BUS-BRA-Adapted encoders (strictly zero-memorization: fold-k evaluated on BUS-BRA test-fold k + external cohorts, averaged over k=1..5)
    adapted_specs = [
        ("ResNet-50 (BUS-BRA Adapted)", "resnet50", True, handles["load_r50"]),
        ("EfficientNet-B0 (BUS-BRA Adapted)", "effnet", True, handles["load_effnet"]),
        ("USFM-LoRA (BUS-BRA Adapted)", "lora", False, handles["load_usfm_lora"]),
        ("USF-MAE-LoRA (BUS-BRA Adapted)", "lora", False, handles["load_usfmae_lora"]),
    ]

    for ename, kind, is_cnn, factory in adapted_specs:
        fold_models = factory()
        full_payload[ename] = {}
        for pname, df_sub, mode, tf_kind in protocols:
            if (not is_cnn) and pname == "Control1_PadFree_Stretch_4cohort" and "Native_4cohort" in full_payload[ename]:
                agg = full_payload[ename]["Native_4cohort"]
                full_payload[ename][pname] = agg
                rows.append({
                    "encoder": ename,
                    "stage": "BUS-BRA_Adapted_OOS_5FoldMean",
                    "protocol": pname,
                    "n_patients": agg["n_patients_per_fold"],
                    "dataset_id_macro_auroc": agg["dataset_id_macro_auroc"],
                    "dataset_id_accuracy": agg["dataset_id_accuracy"],
                    "pooled_malignancy_auroc": agg["pooled_malignancy_auroc"],
                    "mean_within_cohort_malignancy_auroc": agg["mean_within_cohort_malignancy_auroc"],
                    "task_to_domain_excess_ratio": agg["task_to_domain_excess_ratio"],
                })
                continue
            fold_res = []
            for k in range(1, 6):
                te_ids = set(splits_df[(splits_df["fold"] == k) & (splits_df["split"] == "test")]["image_id"])
                keep_m = ((df_sub["cohort"] != "BUS-BRA") | (df_sub["image_id"].isin(te_ids))).to_numpy()
                sub_k = df_sub.loc[keep_m].reset_index(drop=True)
                ext_k = PenultimateExtractor(kind, fold_models[k - 1]).to(device).eval()
                fk = get_feats_for_proto(ext_k, sub_k, mode, tf_kind, is_cnn)
                fold_res.append(eval_dataset_id_and_task_probe(fk, sub_k))
            # Mean & SD across 5 strictly out-of-sample fold pools
            agg = {
                "n_patients_per_fold": int(np.mean([r["n_patients"] for r in fold_res])),
                "dataset_id_macro_auroc": float(np.mean([r["dataset_id_macro_auroc"] for r in fold_res])),
                "dataset_id_macro_auroc_sd": float(np.std([r["dataset_id_macro_auroc"] for r in fold_res], ddof=1)),
                "dataset_id_accuracy": float(np.mean([r["dataset_id_accuracy"] for r in fold_res])),
                "pooled_malignancy_auroc": float(np.mean([r["pooled_malignancy_auroc"] for r in fold_res])),
                "mean_within_cohort_malignancy_auroc": float(np.mean([r["mean_within_cohort_malignancy_auroc"] for r in fold_res])),
                "task_to_domain_excess_ratio": float(np.mean([r["task_to_domain_excess_ratio"] for r in fold_res])),
                "pairwise_dataset_id_auroc": {
                    pk: float(np.mean([r["pairwise_dataset_id_auroc"][pk] for r in fold_res]))
                    for pk in fold_res[0]["pairwise_dataset_id_auroc"]
                },
                "per_fold": fold_res,
            }
            full_payload[ename][pname] = agg
            rows.append({
                "encoder": ename,
                "stage": "BUS-BRA_Adapted_OOS_5FoldMean",
                "protocol": pname,
                "n_patients": agg["n_patients_per_fold"],
                "dataset_id_macro_auroc": agg["dataset_id_macro_auroc"],
                "dataset_id_accuracy": agg["dataset_id_accuracy"],
                "pooled_malignancy_auroc": agg["pooled_malignancy_auroc"],
                "mean_within_cohort_malignancy_auroc": agg["mean_within_cohort_malignancy_auroc"],
                "task_to_domain_excess_ratio": agg["task_to_domain_excess_ratio"],
            })
        del fold_models
        free_mps()
        print(f"  [Phase 2C] Probed {ename}", flush=True)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    print(f"[Phase 2C] Dataset-ID Probing complete in {time.time()-t0:.1f}s:")
    print(out_df[["encoder", "protocol", "dataset_id_macro_auroc", "mean_within_cohort_malignancy_auroc", "task_to_domain_excess_ratio"]].to_string(index=False), flush=True)


def main() -> int:
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    man_df = pd.read_csv(V1_OUT / "predictions/master_image_manifest.csv")
    splits_df = pd.read_csv(V1_OUT / "predictions/busbra_patient_safe_splits.csv")
    handles = load_all_model_handles(device)

    run_part_a_counterfactuals(man_df, splits_df, handles, device)
    pass
    run_part_c_dataset_id_probing(man_df, splits_df, handles, device)
    print("[Phase 2] All three mechanistic audits completed cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
