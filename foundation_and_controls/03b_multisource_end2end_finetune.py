#!/usr/bin/env python3
"""Phase 3B (Paper 1 v2.0 REAL-BUS — Stress Test 4, End-to-End Multi-Source Aggregation):
Fine-tunes 3 representative end-to-end models (`effnet`, `usfm_lora`, `usfmae_lora`)
across the exact same 3 leakage-free multi-source arms from Phase 3A:
  - Arm A1 (Size-matched n=1,064: 532 BUS-BRA + 532 BUSI-WHU, primary seed 20260528) -> BrEaST,
  - Arm A2 (Full pooled n=1,880: BUS-BRA 1,064 + BUSI-WHU 816, bounded site wt <= 2.0x) -> BrEaST,
  - Arm B  (Reverse arm n=1,316: BUS-BRA 1,064 + BrEaST 252, bounded site wt <= 2.0x) -> BUSI-WHU,

Every (model, arm, fold) checkpoints immediately after finishing for clean resume.
After training each (model, arm), audits:
  1. External AUROC & paired Delta-AUROC vs Single-Source S0 (BUS-BRA-only)
  2. External calibration (raw + OOF temp-locked CITL, slope, Brier, ICI + paired Delta-ICI vs S0)
  3. Mode B zero-shot counterfactual reliance (background, bbox_fill, shape) on held-out external cohort
  4. Padding-free Dataset-ID embedding linear recoverability (Germani-2026 test on multi-source encoder)
  5. benign mimic FPR at locked OOF Youden threshold + benign mean logit shift
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.special import expit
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

USFM_CKPT = READY_DIR / "foundation/USFM/USFM_latest.pth"
USFMAE_CKPT = READY_DIR / "foundation/USF-MAE/USF-MAE_full_pretrain_43dataset_100epochs.pt"
SEED = 20260528
MAX_SITE_WEIGHT = 2.0

sys.path.insert(0, str(V2_ROOT))
from common.usfmae_backbone import (  # noqa: E402
    USFMAELoRAClassifier,
    build_usfmae_eval_tf,
    build_usfmae_train_tf,
)

sys.path.insert(0, str(PROJECT / "analysis/code_release_v1"))
from src.transforms import apply_input_mode, build_eval_tf, build_train_tf  # noqa: E402


import common.v1_bridge  # noqa: E402, F401
from v1_common.usfm_backbone import (  # noqa: E402
    USFMLoRAClassifier,
    build_usfm_eval_tf,
    build_usfm_train_tf,
)
from v1_common.stats_utils import (  # noqa: E402
    auc_ci,
    boot_ci,
    calib_metrics,
    fit_temperature,
    lowess_self_vec,
    make_boot_sets,
    paired_auc,
    youden_thr,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def free_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    return apply_input_mode(img, msk, mode=mode, bbox=parse_bbox(bbox_str))


def build_effnet_b0(pretrained: bool = True) -> nn.Module:
    w = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    m = tvm.efficientnet_b0(weights=w)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m


def patient_mean_df(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["cohort", "patient_id"], as_index=False)
        .agg(label=("label", "first"), logit=("logit", "mean"), n_frames=("image_id", "size"))
        .sort_values(["cohort", "patient_id"])
        .reset_index(drop=True)
    )
    agg["prob"] = expit(np.clip(agg["logit"].to_numpy(), -40.0, 40.0))
    return agg


def compute_sample_weights(tr_df: pd.DataFrame) -> tuple[np.ndarray, dict[str, float]]:
    tr = tr_df.copy()
    tr["unit_key"] = tr["cohort"].astype(str) + "::" + tr["patient_id"].astype(str)
    n_fr = tr.groupby("unit_key")["image_id"].transform("count").to_numpy(dtype=np.float64)
    w_pat = 1.0 / n_fr
    site_pats = tr.groupby("cohort")["unit_key"].nunique().to_dict()
    max_p = max(site_pats.values())
    sw_map = {s: float(min(MAX_SITE_WEIGHT, np.sqrt(max_p / max(1, cnt)))) for s, cnt in site_pats.items()}
    w_site = tr["cohort"].map(sw_map).to_numpy(dtype=np.float64)
    sw = w_pat * w_site
    sw *= len(sw) / sw.sum()
    return sw, sw_map


class WeightedImageDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tf,
        is_pil: bool,
        weights: np.ndarray | None = None,
        path_col: str = "image_path",
        mode: str = "whole",
        img_cache: dict[str, Image.Image] | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tf = tf
        self.is_pil = is_pil
        self.weights = weights if weights is not None else np.ones(len(self.df), dtype=np.float32)
        self.path_col = path_col
        self.mode = mode
        self.img_cache = img_cache

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        p = str(r[self.path_col])
        if self.mode == "whole":
            if self.img_cache is not None and p in self.img_cache:
                pil_img = self.img_cache[p]
            else:
                pil_img = Image.open(p).convert("RGB")
            x = self.tf(pil_img) if self.is_pil else self.tf(image=np.asarray(pil_img))["image"]
        else:
            arr = make_cf_rgb(p, str(r["mask_path"]), r.get("bbox", None), self.mode)
            x = self.tf(Image.fromarray(arr)) if self.is_pil else self.tf(image=arr)["image"]
        return {
            "image": x,
            "label": int(r["label"]),
            "weight": float(self.weights[idx]),
            "cohort": str(r["cohort"]),
            "image_id": str(r["image_id"]),
            "patient_id": str(r["patient_id"]),
        }


def infer_model(model: nn.Module, loader: DataLoader, device: torch.device, squeeze: bool) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for b in loader:
            out = model(b["image"].to(device))
            if squeeze and out.ndim == 2:
                out = out.squeeze(1)
            lg = out.detach().cpu().numpy().astype(np.float64)
            for coh, iid, pid, lab, l in zip(b["cohort"], b["image_id"], b["patient_id"], b["label"].numpy(), lg):
                rows.append({"cohort": str(coh), "image_id": str(iid), "patient_id": str(pid), "label": int(lab), "logit": float(l)})
    return pd.DataFrame(rows)


def extract_penultimate(model: nn.Module, model_key: str, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    with torch.no_grad():
        for b in loader:
            x = b["image"].to(device)
            if model_key == "effnet":
                f = torch.flatten(model.avgpool(model.features(x)), 1)
            else:
                f = model.backbone(x)
            chunks.append(f.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(chunks, axis=0)


def probe_dataset_id_padfree(feats: np.ndarray, df_meta: pd.DataFrame) -> dict:
    cohorts = sorted(df_meta["cohort"].unique().tolist())
    c2i = {c: i for i, c in enumerate(cohorts)}
    tmp = df_meta[["cohort", "patient_id", "label"]].copy()
    tmp["unit_key"] = tmp["cohort"].astype(str) + "::" + tmp["patient_id"].astype(str)
    uks = tmp["unit_key"].unique()
    pf, pr = [], []
    for uk in uks:
        ix = np.where(tmp["unit_key"].to_numpy() == uk)[0]
        pf.append(feats[ix].mean(axis=0))
        pr.append({"unit_key": uk, "cohort": tmp.iloc[ix[0]]["cohort"], "cid": c2i[tmp.iloc[ix[0]]["cohort"]], "label": int(tmp.iloc[ix[0]]["label"])})
    X = np.stack(pf, axis=0)
    pdf = pd.DataFrame(pr)
    y_dom = pdf["cid"].to_numpy()
    y_mal = pdf["label"].to_numpy()
    strata = pdf["cohort"].astype(str) + "_" + pdf["label"].astype(str)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_d = np.zeros((len(pdf), len(cohorts)), dtype=np.float64)
    oof_m = np.zeros(len(pdf), dtype=np.float64)
    for tr, te in skf.split(X, strata, groups=pdf["unit_key"]):
        sc = StandardScaler().fit(X[tr])
        xt, xe = sc.transform(X[tr]), sc.transform(X[te])
        cd = LogisticRegression(C=1.0, max_iter=3000, random_state=SEED).fit(xt, y_dom[tr])
        oof_d[te] = cd.predict_proba(xe)
        cm = LogisticRegression(C=1.0, max_iter=3000, random_state=SEED).fit(xt, y_mal[tr])
        oof_m[te] = cm.decision_function(xe)
    dom_auc = float(roc_auc_score(y_dom, oof_d, multi_class="ovr", average="macro"))
    within = [float(roc_auc_score(y_mal[pdf["cohort"] == c], oof_m[pdf["cohort"] == c])) for c in cohorts]
    mean_mal = float(np.mean(within))
    return {
        "dataset_id_macro_auroc": dom_auc,
        "mean_within_cohort_malignancy_auroc": mean_mal,
        "task_to_domain_excess_ratio": float((mean_mal - 0.5) / max(1e-6, dom_auc - 0.5)),
    }


def load_s0_baseline_preds(model_key: str, cohort: str) -> pd.DataFrame:
    """Load verified Single-Source S0 (BUS-BRA-only) patient predictions for paired comparison."""
    tag_map = {"BrEaST": "breast", "BUSI-WHU": "whu"}
    t = tag_map[cohort]
    if model_key == "effnet":
        p = V1_OUT / f"predictions/effnetb0_b3_{t}_patient.csv"
        p_oof = V1_OUT / "predictions/effnetb0_b3_busbra_patient.csv"
    elif model_key == "usfm_lora":
        p = V1_OUT / f"predictions/usfm_lora_{t}_patient.csv"
        p_oof = V1_OUT / "predictions/usfm_lora_busbra_patient.csv"
    elif model_key == "usfmae_lora":
        p = V2_OUT / f"predictions/usfmae_lora_{t}_patient.csv"
        p_oof = V2_OUT / "predictions/usfmae_lora_busbra_patient.csv"
    else:
        raise ValueError(model_key)
    df = pd.read_csv(p)
    df["patient_id"] = df["patient_id"].astype(str)
    df = df.sort_values("patient_id").reset_index(drop=True)
    oof = pd.read_csv(p_oof)
    T_s0 = fit_temperature(oof["logit"].to_numpy(), oof["label"].to_numpy())
    df["prob_temp_locked"] = expit(np.clip(df["logit"].to_numpy() / T_s0, -40.0, 40.0))
    return df


def run_model_arm(
    model_key: str,
    arm_key: str,
    man_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    eval_cohorts: list[str],
    pil_cache: dict[str, Image.Image],
    device: torch.device,
) -> dict:
    t0 = time.time()
    ms_dir = V2_OUT / "multisource"
    ckpt_dir = ms_dir / f"checkpoints/{model_key}_{arm_key}"
    pred_dir = ms_dir / "end2end_preds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    sum_path = pred_dir / f"{model_key}_{arm_key}_summary.json"
    if sum_path.exists():
        print(f"[Phase 3B] Loaded cached summary for {model_key} x {arm_key}", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    is_eff = (model_key == "effnet")
    is_pil = not is_eff
    squeeze = is_eff
    if model_key == "effnet":
        train_tf, eval_tf = build_train_tf(224), build_eval_tf(224)
        lr, wd, max_ep, patience = 1e-4, 1e-4, 40, 8
    elif model_key == "usfm_lora":
        train_tf, eval_tf = build_usfm_train_tf(224), build_usfm_eval_tf(224)
        lr, wd, max_ep, patience = 5e-4, 1e-2, 25, 6
    else:
        train_tf, eval_tf = build_usfmae_train_tf(224), build_usfmae_eval_tf(224)
        lr, wd, max_ep, patience = 5e-4, 1e-2, 25, 6

    def make_model() -> nn.Module:
        if model_key == "effnet":
            return build_effnet_b0(pretrained=True)
        if model_key == "usfm_lora":
            return USFMLoRAClassifier(USFM_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
        return USFMAELoRAClassifier(USFMAE_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)

    train_ids_all = set(splits_df[splits_df["fold"] == 1]["image_id"].astype(str))
    pool_df = man_df[man_df["image_id"].astype(str).isin(train_ids_all)].reset_index(drop=True)

    print(f"[Phase 3B] Running {model_key} x {arm_key} (n_img={len(pool_df)}, sites={pool_df['cohort'].value_counts().to_dict()}) on {device}", flush=True)
    oof_frames = []
    fold_models = []
    fold_metrics = []
    site_w_used = {}
    ckpt_hashes = {}

    for k in range(1, 6):
        tf0 = time.time()
        set_all_seeds(SEED + 300 + k)
        sp_k = splits_df[splits_df["fold"] == k]
        tr_ids = set(sp_k[sp_k["split"] == "train"]["image_id"].astype(str))
        va_ids = set(sp_k[sp_k["split"] == "valid"]["image_id"].astype(str))
        te_ids = set(sp_k[sp_k["split"] == "test"]["image_id"].astype(str))

        tr_df = pool_df[pool_df["image_id"].astype(str).isin(tr_ids)].reset_index(drop=True)
        va_df = pool_df[pool_df["image_id"].astype(str).isin(va_ids)].reset_index(drop=True)
        te_df = pool_df[pool_df["image_id"].astype(str).isin(te_ids)].reset_index(drop=True)

        sw, sw_map = compute_sample_weights(tr_df)
        site_w_used = sw_map

        va_loader = DataLoader(WeightedImageDataset(va_df, eval_tf, is_pil, img_cache=pil_cache), batch_size=64, shuffle=False, num_workers=0)
        te_loader = DataLoader(WeightedImageDataset(te_df, eval_tf, is_pil, img_cache=pil_cache), batch_size=64, shuffle=False, num_workers=0)

        fdir = ckpt_dir / f"fold{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        sp_path = fdir / "state.pt"

        model = make_model().to(device)
        if sp_path.exists():
            saved = torch.load(sp_path, map_location="cpu", weights_only=False)
            if is_eff:
                model.load_state_dict(saved["state_dict"], strict=True)
            else:
                model.load_trainable_state_dict(saved["trainable_state_dict"])
            best_ep = saved["meta"]["best_epoch"]
            best_auc = saved["meta"]["valid_auc"]
            print(f"  [{model_key}_{arm_key} Fold {k}] Resumed checkpoint (ep={best_ep}, valid_AUC={best_auc:.4f})", flush=True)
        else:
            tr_loader = DataLoader(WeightedImageDataset(tr_df, train_tf, is_pil, weights=sw, img_cache=pil_cache), batch_size=32, shuffle=True, num_workers=0)
            trainable = [p for p in model.parameters() if p.requires_grad]
            y_tr = tr_df["label"].to_numpy()
            pos_w = torch.tensor([max(1, int((y_tr == 0).sum())) / max(1, int(y_tr.sum()))], device=device, dtype=torch.float32)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")
            opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
            sched = None if is_eff else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=1e-6)

            best_auc, best_state, best_ep, stale = -1.0, None, 0, 0
            for ep in range(1, max_ep + 1):
                model.train()
                for b in tr_loader:
                    x = b["image"].to(device)
                    y = b["label"].float().to(device)
                    w = b["weight"].float().to(device)
                    opt.zero_grad(set_to_none=True)
                    out = model(x)
                    if squeeze and out.ndim == 2:
                        out = out.squeeze(1)
                    loss_vec = crit(out, y)
                    loss = (loss_vec * w).sum() / torch.clamp(w.sum(), min=1e-6)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss in {model_key}_{arm_key} fold {k} ep {ep}")
                    loss.backward()
                    if not is_eff:
                        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                if sched is not None:
                    sched.step()

                va_p = patient_mean_df(infer_model(model, va_loader, device, squeeze))
                va_auc = float(roc_auc_score(va_p["label"], va_p["logit"]))
                if va_auc > best_auc + 1e-6:
                    best_auc = va_auc
                    best_ep = ep
                    best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()} if is_eff else model.trainable_state_dict()
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        break
            assert best_state is not None
            if is_eff:
                model.load_state_dict(best_state, strict=True)
            else:
                model.load_trainable_state_dict(best_state)
            te_tmp = patient_mean_df(infer_model(model, te_loader, device, squeeze))
            te_auc_tmp = float(roc_auc_score(te_tmp["label"], te_tmp["logit"]))
            save_key = "state_dict" if is_eff else "trainable_state_dict"
            torch.save({
                save_key: best_state,
                "meta": {"model": model_key, "arm": arm_key, "fold": k, "best_epoch": best_ep, "valid_auc": best_auc, "test_auc": te_auc_tmp, "site_weights": sw_map},
            }, sp_path)

        model.eval()
        te_preds = infer_model(model, te_loader, device, squeeze)
        te_preds["fold"] = k
        te_pat = patient_mean_df(te_preds)
        te_auc = float(roc_auc_score(te_pat["label"], te_pat["logit"]))
        oof_frames.append(te_preds)
        fold_models.append(model)
        ckpt_hashes[f"fold{k}"] = sha256_file(sp_path)
        fold_metrics.append({"fold": k, "best_epoch": best_ep, "valid_auc": best_auc, "test_auc": te_auc, "elapsed_sec": round(time.time() - tf0, 1)})
        print(f"  [{model_key}_{arm_key} Fold {k}] ep={best_ep:2d} | valid={best_auc:.4f} | test={te_auc:.4f} ({time.time()-tf0:.1f}s)", flush=True)

    oof_img = pd.concat(oof_frames, ignore_index=True)
    oof_pat = patient_mean_df(oof_img)
    oof_pat.to_csv(pred_dir / f"{model_key}_{arm_key}_oof_patient.csv", index=False)

    T_oof = fit_temperature(oof_pat["logit"].to_numpy(), oof_pat["label"].to_numpy())
    thr_youden = youden_thr(oof_pat["label"].to_numpy(), oof_pat["logit"].to_numpy())
    per_site_oof = {
        s: float(roc_auc_score(oof_pat.loc[oof_pat["cohort"] == s, "label"], oof_pat.loc[oof_pat["cohort"] == s, "logit"]))
        for s in sorted(oof_pat["cohort"].unique().tolist())
    }

    # Evaluate frozen 5-fold ensemble on held-out external cohorts
    ext_summary = {}
    for cn in eval_cohorts:
        sub = man_df[man_df["cohort"] == cn].reset_index(drop=True)
        dl = DataLoader(WeightedImageDataset(sub, eval_tf, is_pil, img_cache=pil_cache), batch_size=64, shuffle=False, num_workers=0)
        f_dfs = [infer_model(m, dl, device, squeeze) for m in fold_models]
        img_out = f_dfs[0][["cohort", "image_id", "patient_id", "label"]].copy()
        img_out["logit"] = np.mean([d["logit"].to_numpy() for d in f_dfs], axis=0)
        pat = patient_mean_df(img_out)
        pat["prob_temp_locked"] = expit(np.clip(pat["logit"].to_numpy() / T_oof, -40.0, 40.0))
        pat.to_csv(pred_dir / f"{model_key}_{arm_key}_{cn.lower().replace('-', '')}_patient.csv", index=False)

        y = pat["label"].to_numpy()
        lg = pat["logit"].to_numpy()
        bs = make_boot_sets(pat["patient_id"].to_numpy(), y, True)
        a, lo, hi = auc_ci(y, lg, bs)

        s0 = load_s0_baseline_preds(model_key, cn)
        assert (pat["patient_id"].astype(str).to_numpy() == s0["patient_id"].astype(str).to_numpy()).all()
        dp = paired_auc(y, lg, s0["logit"].to_numpy(), bs)

        allow_ici = (cn != "")
        citl_r, sl_r, br_r, ici_r = calib_metrics(y, pat["prob"].to_numpy(), compute_ici=allow_ici)
        citl_c, sl_c, br_c, ici_c = calib_metrics(y, pat["prob_temp_locked"].to_numpy(), compute_ici=allow_ici)

        # Paired bootstrap Delta-ICI (temp-locked multi-source minus temp-locked S0)
        delta_ici_info = None
        if allow_ici:
            def _fast_ici(yv, pv):
                pc = np.clip(pv, 1e-6, 1.0 - 1e-6)
                return float(np.mean(np.abs(lowess_self_vec(pc, yv) - pc)))
            p_ms = pat["prob_temp_locked"].to_numpy()
            p_s0 = s0["prob_temp_locked"].to_numpy()
            ici_s0 = _fast_ici(y, p_s0)
            d_ici = float(ici_c - ici_s0)
            dlo, dhi, _ = boot_ci(
                lambda ix: _fast_ici(y[ix], p_ms[ix]) - _fast_ici(y[ix], p_s0[ix])
                if len(np.unique(y[ix])) == 2 else np.nan,
                bs[:500],
            )
            delta_ici_info = {"ici_ms_temp": ici_c, "ici_s0_temp": ici_s0, "delta_ici": d_ici, "ci_lo": dlo, "ci_hi": dhi}

        pred_y = (lg >= thr_youden).astype(int)
        entry = {
            "n_patients": int(len(pat)),
            "auroc": a, "ci_lo": lo, "ci_hi": hi,
            "s0_auroc": float(roc_auc_score(y, s0["logit"].to_numpy())),
            "delta_auroc_vs_S0": dp["delta"], "delta_ci_lo": dp["ci_lo"], "delta_ci_hi": dp["ci_hi"], "p_delong_vs_S0": dp["p_delong"],
            "sens_at_locked_youden": float(np.mean(pred_y[y == 1] == 1)),
            "spec_at_locked_youden": float(np.mean(pred_y[y == 0] == 0)),
            "benign_fpr_at_locked_youden": float(1.0 - np.mean(pred_y[y == 0] == 0)),
            "benign_mean_logit": float(np.mean(lg[y == 0])),
            "malignant_mean_logit": float(np.mean(lg[y == 1])),
            "raw_citl": citl_r, "raw_slope": sl_r, "raw_brier": br_r, "raw_ici": None if not allow_ici else ici_r,
            "temp_citl": citl_c, "temp_slope": sl_c, "temp_brier": br_c, "temp_ici": None if not allow_ici else ici_c,
            "paired_delta_ici_vs_S0": delta_ici_info,
        }

        # Mode B zero-shot counterfactual reliance on held-out masked cohort (BrEaST or BUSI-WHU)
        if cn in ("BrEaST", "BUSI-WHU"):
            cf_res = {}
            for cmode in ("background", "bbox_fill", "shape"):
                cdl = DataLoader(WeightedImageDataset(sub, eval_tf, is_pil, mode=cmode), batch_size=64, shuffle=False, num_workers=0)
                cf_dfs = [infer_model(m, cdl, device, squeeze) for m in fold_models]
                c_img = cf_dfs[0][["cohort", "image_id", "patient_id", "label"]].copy()
                c_img["logit"] = np.mean([d["logit"].to_numpy() for d in cf_dfs], axis=0)
                cpat = patient_mean_df(c_img)
                ca, clo, chi = auc_ci(cpat["label"].to_numpy(), cpat["logit"].to_numpy(), bs)
                cf_res[cmode] = {"auroc": ca, "ci_lo": clo, "ci_hi": chi}
            entry["mode_b_counterfactuals"] = cf_res

        ext_summary[cn] = entry

    # Padding-free Dataset-ID embedding probe on multi-source fine-tuned encoder (strictly OOS fold-1..5 mean)
    stretch_tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    did_folds = []
    for k in range(1, 6):
        sp_k = splits_df[splits_df["fold"] == k]
        tr_va_ids = set(sp_k[sp_k["split"].isin(["train", "valid"])]["image_id"].astype(str))
        # Keep ONLY unseen images: test fold k of training pool + all held-out external cohorts
        oos_df = man_df[~man_df["image_id"].astype(str).isin(tr_va_ids)].reset_index(drop=True)
        dl_did = DataLoader(WeightedImageDataset(oos_df, stretch_tf, is_pil=True, img_cache=pil_cache), batch_size=64, shuffle=False, num_workers=0)
        fk = extract_penultimate(fold_models[k - 1], model_key, dl_did, device)
        did_folds.append(probe_dataset_id_padfree(fk, oos_df))
    did_summary = {
        "padfree_dataset_id_macro_auroc": float(np.mean([d["dataset_id_macro_auroc"] for d in did_folds])),
        "padfree_dataset_id_sd": float(np.std([d["dataset_id_macro_auroc"] for d in did_folds], ddof=1)),
        "padfree_within_malignancy_auroc": float(np.mean([d["mean_within_cohort_malignancy_auroc"] for d in did_folds])),
        "padfree_task_to_domain_ratio": float(np.mean([d["task_to_domain_excess_ratio"] for d in did_folds])),
    }

    del fold_models
    free_mps()

    payload = {
        "model": model_key,
        "arm": arm_key,
        "n_train_patients": int(len(oof_pat)),
        "site_weights_capped": site_w_used,
        "oof_pooled_auroc": float(roc_auc_score(oof_pat["label"], oof_pat["logit"])),
        "oof_per_site_auroc": per_site_oof,
        "oof_locked_temp_T": float(T_oof),
        "oof_locked_youden_logit": float(thr_youden),
        "fold_metrics": fold_metrics,
        "checkpoint_sha256": ckpt_hashes,
        "external": ext_summary,
        "dataset_id_padfree_oos_5fold": did_summary,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    sum_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase 3B] Done {model_key} x {arm_key} in {payload['total_elapsed_sec']}s | DID={did_summary['padfree_dataset_id_macro_auroc']:.4f}", flush=True)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="effnet,usfm_lora,usfmae_lora")
    ap.add_argument("--arms", default="A1,A2,B")
    args = ap.parse_args()

    models_req = [m.strip() for m in args.models.split(",") if m.strip()]
    arms_req = [a.strip() for a in args.arms.split(",") if a.strip()]

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    man_df = pd.read_csv(V1_OUT / "predictions/master_image_manifest.csv").reset_index(drop=True)
    ms_dir = V2_OUT / "multisource"

    arm_cfg = {
        "A1": (ms_dir / f"splits_arm_A1_seed{SEED}.csv", ["BrEaST"]),
        "A2": (ms_dir / "splits_arm_A2.csv", ["BrEaST"]),
        "B": (ms_dir / "splits_arm_B.csv", ["BUSI-WHU"]),
    }

    # Preload all 3,382 RGB images into RAM once (~700 MB) for fast disk-free epochs
    pil_cache = {str(p): Image.open(str(p)).convert("RGB") for p in man_df["image_path"].unique()}
    print(f"[Phase 3B] Preloaded {len(pil_cache)} images into RAM.", flush=True)

    for mk in models_req:
        for ak in arms_req:
            sp_path, eval_cs = arm_cfg[ak]
            sp_df = pd.read_csv(sp_path)
            run_model_arm(mk, ak, man_df, sp_df, eval_cs, pil_cache, device)

    # Aggregate ALL completed {model}_{arm}_summary.json files cleanly
    rows = []
    full = []
    pred_dir = ms_dir / "end2end_preds"
    for mk in ("effnet", "usfm_lora", "usfmae_lora"):
        for ak in ("A1", "A2", "B"):
            sp_json = pred_dir / f"{mk}_{ak}_summary.json"
            if not sp_json.exists():
                continue
            res = json.loads(sp_json.read_text(encoding="utf-8"))
            full.append(res)
            for cn, ed in res["external"].items():
                rows.append({
                    "model": mk,
                    "arm": ak,
                    "n_train_patients": res["n_train_patients"],
                    "eval_cohort": cn,
                    "auroc": ed["auroc"],
                    "ci_lo": ed["ci_lo"],
                    "ci_hi": ed["ci_hi"],
                    "s0_auroc": ed["s0_auroc"],
                    "delta_vs_S0": ed["delta_auroc_vs_S0"],
                    "p_delong_vs_S0": ed["p_delong_vs_S0"],
                    "benign_fpr_youden": ed["benign_fpr_at_locked_youden"],
                    "benign_mean_logit": ed["benign_mean_logit"],
                    "temp_ici": ed["temp_ici"],
                    "delta_ici_vs_S0": ed["paired_delta_ici_vs_S0"]["delta_ici"] if ed["paired_delta_ici_vs_S0"] else np.nan,
                    "cf_bbox_fill_auroc": ed.get("mode_b_counterfactuals", {}).get("bbox_fill", {}).get("auroc", np.nan),
                    "cf_bg_only_auroc": ed.get("mode_b_counterfactuals", {}).get("background", {}).get("auroc", np.nan),
                    "padfree_dataset_id_auroc": res["dataset_id_padfree_oos_5fold"]["padfree_dataset_id_macro_auroc"],
                })

    pd.DataFrame(rows).to_csv(ms_dir / "end2end_multisource_summary.csv", index=False)
    (ms_dir / "end2end_multisource_full.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print("[Phase 3B] Completed requested end-to-end multi-source runs cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
