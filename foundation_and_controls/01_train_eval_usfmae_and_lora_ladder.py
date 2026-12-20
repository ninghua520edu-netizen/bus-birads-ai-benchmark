#!/usr/bin/env python3
"""Phase 1 (Paper 1 v2.0 REAL-BUS):
1. Extract & cache 768-D frozen USF-MAE CLS features across all 4 cohorts.
2. Train & evaluate 5-fold patient-disjoint USF-MAE Linear Probe (USF-MAE-LP) on BUS-BRA,
   strictly frozen externally across BrEaST, BUSI-WHU,, and.
3. Train & evaluate 5-fold USF-MAE-LoRA (r=8, alpha=16, blocks 8..11) on Apple Silicon MPS
   (float32, exact hyperparameter parity with USFM-LoRA, per-fold checkpoint-resumable).
4. Train & evaluate monotonic Adaptation-Depth Ladder conservative LoRA-light
   (r=4, alpha=8, blocks 10..11) on BOTH USFM and USF-MAE (5 folds each, resumable).

Supports `--stage lp` (fast ~2 min), `--stage lora` (all 3 LoRA 5-fold runs), or `--stage all`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(os.environ.get("BUS_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
V2_ROOT = PROJECT / "analysis/experiments/paper1_v2_realbus"
V2_OUT = V2_ROOT / "outputs"
V1_ROOT = PROJECT / "analysis/experiments/paper1_v1_natcomm"
V1_OUT = V1_ROOT / "outputs"
READY_DIR = PROJECT / "results/models/ready"

import importlib.util

sys.path.insert(0, str(V2_ROOT))
from common.usfmae_backbone import (  # noqa: E402
    USFMAELoRAClassifier,
    build_usfmae_eval_tf,
    build_usfmae_train_tf,
    load_usfmae_encoder,
)


def _load_v1_usfm_backbone():
    spec = importlib.util.spec_from_file_location(
        "v1_usfm_backbone", str(V1_ROOT / "scripts/common/usfm_backbone.py")
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_v1_usfm = _load_v1_usfm_backbone()
USFMLoRAClassifier = _v1_usfm.USFMLoRAClassifier
build_usfm_eval_tf = _v1_usfm.build_usfm_eval_tf
build_usfm_train_tf = _v1_usfm.build_usfm_train_tf

USFM_CKPT = READY_DIR / "foundation/USFM/USFM_latest.pth"
USFMAE_CKPT = READY_DIR / "foundation/USF-MAE/USF-MAE_full_pretrain_43dataset_100epochs.pt"
SEED = 20260528


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class PILImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf, path_col: str = "image_path", img_cache: dict[str, Image.Image] | None = None) -> None:
        self.df = df.reset_index(drop=True)
        self.tf = tf
        self.path_col = path_col
        self.img_cache = img_cache

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        p = str(row[self.path_col])
        img = self.img_cache[p] if (self.img_cache is not None and p in self.img_cache) else Image.open(p).convert("RGB")
        x = self.tf(img)
        return {
            "image": x,
            "label": int(row["label"]),
            "image_id": str(row["image_id"]),
            "patient_id": str(row["patient_id"]),
        }


def patient_mean_logit(df_img: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df_img.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), logit=("logit", "mean"), n_frames=("image_id", "size"))
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    agg["prob"] = 1.0 / (1.0 + np.exp(-np.clip(agg["logit"].to_numpy(), -40.0, 40.0)))
    return agg


def extract_usfmae_features(man_df: pd.DataFrame, device: torch.device) -> tuple[np.ndarray, pd.DataFrame]:
    feat_dir = V2_OUT / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    npz_p = feat_dir / "usfmae_whole_4cohort_feats.npz"
    meta_p = feat_dir / "usfmae_whole_4cohort_meta.csv"
    if npz_p.exists() and meta_p.exists():
        meta_df = pd.read_csv(meta_p)
        feats = np.load(npz_p)["features"].astype(np.float64)
        assert len(feats) == len(meta_df) and feats.shape[1] == 768 and np.isfinite(feats).all()
        print(f"[Phase 1] Loaded cached USF-MAE features: {feats.shape}", flush=True)
        return feats, meta_df

    t0 = time.time()
    yc_leg["image_path"] = yc_leg["legacy_image_path"]
    all_df = pd.concat([man_df.copy()], ignore_index=True).reset_index(drop=True)

    enc = load_usfmae_encoder(USFMAE_CKPT, device=device)
    ds = PILImageDataset(all_df, build_usfmae_eval_tf(224), path_col="image_path")
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    chunks = []
    with torch.no_grad():
        for batch in loader:
            f = enc(batch["image"].to(device)).detach().cpu().numpy().astype(np.float64)
            chunks.append(f)
    feats = np.concatenate(chunks, axis=0)
    assert feats.shape == (len(all_df), 768) and np.isfinite(feats).all()

    np.savez_compressed(npz_p, features=feats.astype(np.float32))
    meta_out = all_df[["cohort", "image_id", "patient_id", "label", "fold", "image_path"]].copy()
    meta_out.to_csv(meta_p, index=False)
    print(f"[Phase 1] Extracted & cached USF-MAE 768-D CLS features {feats.shape} in {time.time()-t0:.1f}s", flush=True)
    return feats, meta_out


def run_usfmae_lp(feats: np.ndarray, meta_df: pd.DataFrame, splits_df: pd.DataFrame) -> dict:
    pred_dir = V2_OUT / "predictions"
    head_dir = V2_OUT / "checkpoints/usfmae_lp"
    pred_dir.mkdir(parents=True, exist_ok=True)
    head_dir.mkdir(parents=True, exist_ok=True)

    bus_m = (meta_df["cohort"] == "BUS-BRA").to_numpy()
    bus_meta = meta_df.loc[bus_m].copy().reset_index(drop=True)
    bus_x = feats[bus_m]

    oof_logits = np.full(len(bus_meta), np.nan, dtype=np.float64)
    heads = {}
    fold_info = []
    for k in range(1, 6):
        sp = splits_df[splits_df["fold"] == k]
        tr_ids = set(sp[sp["split"] == "train"]["image_id"])
        va_ids = set(sp[sp["split"] == "valid"]["image_id"])
        te_ids = set(sp[sp["split"] == "test"]["image_id"])

        tr_m = bus_meta["image_id"].isin(tr_ids).to_numpy()
        va_m = bus_meta["image_id"].isin(va_ids).to_numpy()
        te_m = bus_meta["image_id"].isin(te_ids).to_numpy()

        sc = StandardScaler().fit(bus_x[tr_m])
        xt = sc.transform(bus_x[tr_m])
        xv = sc.transform(bus_x[va_m])

        nt = bus_meta.loc[tr_m].groupby("patient_id")["image_id"].transform("count").to_numpy()
        sw = 1.0 / nt
        sw *= len(sw) / sw.sum()
        y_tr = bus_meta.loc[tr_m, "label"].to_numpy()

        best_auc, best_clf, best_c = -1.0, None, None
        for c_val in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=c_val, solver="lbfgs", tol=1e-6, max_iter=5000, random_state=SEED)
            clf.fit(xt, y_tr, sample_weight=sw)
            va_sub = bus_meta.loc[va_m, ["patient_id", "label"]].copy()
            va_sub["z"] = clf.decision_function(xv)
            va_pat = va_sub.groupby("patient_id", as_index=False).agg(label=("label", "first"), z=("z", "mean"))
            vauc = float(roc_auc_score(va_pat["label"], va_pat["z"]))
            if vauc > best_auc + 1e-6:
                best_auc, best_clf, best_c = vauc, clf, c_val
        assert best_clf is not None
        te_z = best_clf.decision_function(sc.transform(bus_x[te_m]))
        oof_logits[te_m] = te_z
        te_sub = bus_meta.loc[te_m, ["patient_id", "label"]].copy()
        te_sub["z"] = te_z
        te_pat = te_sub.groupby("patient_id", as_index=False).agg(label=("label", "first"), z=("z", "mean"))
        te_auc = float(roc_auc_score(te_pat["label"], te_pat["z"]))
        heads[k] = {"scaler": sc, "model": best_clf, "C": best_c}
        joblib.dump(heads[k], head_dir / f"fold{k}.joblib")
        fold_info.append({"fold": k, "best_C": best_c, "valid_auc": best_auc, "test_auc": te_auc})

    assert np.isfinite(oof_logits).all()
    bus_meta["logit"] = oof_logits
    bus_meta["prob"] = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -40.0, 40.0)))
    bus_meta.to_csv(pred_dir / "usfmae_lp_busbra_image.csv", index=False)
    bus_pat = patient_mean_logit(bus_meta[["image_id", "patient_id", "label", "logit"]]).merge(
        bus_meta[["patient_id", "fold"]].drop_duplicates(), on="patient_id", how="left"
    )
    bus_pat.to_csv(pred_dir / "usfmae_lp_busbra_patient.csv", index=False)
    aucs = {"BUS-BRA": float(roc_auc_score(bus_pat["label"], bus_pat["logit"]))}
    print(f"  [USF-MAE-LP BUS-BRA OOF] n_pat={len(bus_pat)} | AUROC={aucs['BUS-BRA']:.4f}", flush=True)

    for cname, tag in [("BrEaST", "breast"), ("BUSI-WHU", "whu")]:
        msk = (meta_df["cohort"] == cname).to_numpy()
        sub = meta_df.loc[msk].copy().reset_index(drop=True)
        sx = feats[msk]
        fl = np.column_stack([heads[k]["model"].decision_function(heads[k]["scaler"].transform(sx)) for k in range(1, 6)])
        sub["logit"] = fl.mean(axis=1)
        for k in range(1, 6):
            sub[f"logit_fold{k}"] = fl[:, k - 1]
        sub["prob"] = 1.0 / (1.0 + np.exp(-np.clip(sub["logit"].to_numpy(), -40.0, 40.0)))
        sub.to_csv(pred_dir / f"usfmae_lp_{tag}_image.csv", index=False)
        pat = patient_mean_logit(sub[["image_id", "patient_id", "label", "logit"]])
        pat.to_csv(pred_dir / f"usfmae_lp_{tag}_patient.csv", index=False)
        aucs[cname] = float(roc_auc_score(pat["label"], pat["logit"]))
        print(f"  [USF-MAE-LP {cname}] n_pat={len(pat)} | AUROC={aucs[cname]:.4f}", flush=True)

    summary = {"fold_info": fold_info, "four_cohort_auroc": aucs}
    (pred_dir / "usfmae_lp_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def infer_lora(model: nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            lg = model(x).detach().cpu().numpy()
            pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -40.0, 40.0)))
            for iid, pid, lab, l, p in zip(batch["image_id"], batch["patient_id"], batch["label"].numpy(), lg, pr):
                rows.append({"image_id": str(iid), "patient_id": str(pid), "label": int(lab), "logit": float(l), "prob": float(p)})
    return pd.DataFrame(rows)


def train_eval_lora_family(
    tag_name: str,
    family: str,
    target_blocks: tuple[int, ...],
    r: int,
    alpha: int,
    man_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    bus_pil_cache: dict[str, Image.Image],
    device: torch.device,
) -> dict:
    """Train & evaluate a 5-fold LoRA configuration (resumable per fold)."""
    t0 = time.time()
    pred_dir = V2_OUT / "predictions"
    ckpt_root = V2_OUT / f"checkpoints/{tag_name}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    train_tf = build_usfmae_train_tf(224) if family == "usfmae" else build_usfm_train_tf(224)
    eval_tf = build_usfmae_eval_tf(224) if family == "usfmae" else build_usfm_eval_tf(224)

    def make_model() -> nn.Module:
        if family == "usfmae":
            return USFMAELoRAClassifier(USFMAE_CKPT, target_blocks=target_blocks, r=r, alpha=alpha, dropout=0.05)
        return USFMLoRAClassifier(USFM_CKPT, target_blocks=target_blocks, r=r, alpha=alpha, dropout=0.05)

    bus_df = man_df[man_df["cohort"] == "BUS-BRA"].copy()
    oof_frames = []
    ckpt_hashes = {}
    fold_models = []
    fold_metrics = []

    print(f"[Phase 1] Starting {tag_name} ({family}, blocks={target_blocks}, r={r}, alpha={alpha}) on {device}", flush=True)
    for k in range(1, 6):
        tf_start = time.time()
        set_all_seeds(SEED + 100 + k)
        sp_k = splits_df[splits_df["fold"] == k]
        tr_ids = set(sp_k[sp_k["split"] == "train"]["image_id"])
        va_ids = set(sp_k[sp_k["split"] == "valid"]["image_id"])
        te_ids = set(sp_k[sp_k["split"] == "test"]["image_id"])

        tr_df = bus_df[bus_df["image_id"].isin(tr_ids)].reset_index(drop=True)
        va_df = bus_df[bus_df["image_id"].isin(va_ids)].reset_index(drop=True)
        te_df = bus_df[bus_df["image_id"].isin(te_ids)].reset_index(drop=True)

        va_loader = DataLoader(PILImageDataset(va_df, eval_tf, img_cache=bus_pil_cache), batch_size=64, shuffle=False, num_workers=0)
        te_loader = DataLoader(PILImageDataset(te_df, eval_tf, img_cache=bus_pil_cache), batch_size=64, shuffle=False, num_workers=0)

        fdir = ckpt_root / f"fold{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        sp_path = fdir / "lora_state.pt"

        model = make_model().to(device)
        if sp_path.exists():
            saved = torch.load(sp_path, map_location="cpu", weights_only=False)
            model.load_trainable_state_dict(saved["trainable_state_dict"])
            meta = saved["meta"]
            best_epoch = meta["best_epoch"]
            best_auc = meta["valid_auc"]
            print(f"  [{tag_name} Fold {k}] Resumed checkpoint (best_ep={best_epoch}, valid_AUC={best_auc:.4f})", flush=True)
        else:
            tr_loader = DataLoader(PILImageDataset(tr_df, train_tf, img_cache=bus_pil_cache), batch_size=32, shuffle=True, num_workers=0)
            trainable = [p for p in model.parameters() if p.requires_grad]
            y_tr = tr_df["label"].to_numpy()
            pos_w = torch.tensor([max(1, int((y_tr == 0).sum())) / max(1, int(y_tr.sum()))], device=device, dtype=torch.float32)
            crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
            opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=1e-2)
            max_epochs = 25
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-6)

            best_auc, best_state, best_epoch, stale, patience = -1.0, None, 0, 0, 6
            for ep in range(1, max_epochs + 1):
                model.train()
                for batch in tr_loader:
                    x = batch["image"].to(device)
                    y = batch["label"].float().to(device)
                    opt.zero_grad(set_to_none=True)
                    lg = model(x)
                    loss = crit(lg, y)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"NaN loss in {tag_name} fold {k} ep {ep}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                sched.step()

                va_preds = infer_lora(model, va_loader, device)
                va_pat = patient_mean_logit(va_preds)
                va_auc = float(roc_auc_score(va_pat["label"], va_pat["logit"]))
                if va_auc > best_auc + 1e-6:
                    best_auc = va_auc
                    best_epoch = ep
                    best_state = model.trainable_state_dict()
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        break
            assert best_state is not None
            model.load_trainable_state_dict(best_state)
            te_preds_tmp = infer_lora(model, te_loader, device)
            te_auc_tmp = float(roc_auc_score(patient_mean_logit(te_preds_tmp)["label"], patient_mean_logit(te_preds_tmp)["logit"]))
            torch.save({
                "trainable_state_dict": best_state,
                "meta": {"fold": k, "seed": SEED, "family": family, "blocks": list(target_blocks), "r": r, "alpha": alpha, "best_epoch": best_epoch, "valid_auc": best_auc, "test_auc": te_auc_tmp},
            }, sp_path)

        model.eval()
        te_preds = infer_lora(model, te_loader, device)
        te_preds["fold"] = k
        te_pat = patient_mean_logit(te_preds)
        te_auc = float(roc_auc_score(te_pat["label"], te_pat["logit"]))
        oof_frames.append(te_preds)
        ckpt_hashes[f"fold{k}"] = sha256_file(sp_path)
        fold_models.append(model)
        fold_metrics.append({"fold": k, "best_epoch": best_epoch, "valid_auc": best_auc, "test_auc": te_auc, "elapsed_sec": round(time.time() - tf_start, 1)})
        print(f"  [{tag_name} Fold {k}] best_ep={best_epoch:2d} | valid_AUC={best_auc:.4f} | test_AUC={te_auc:.4f} ({time.time()-tf_start:.1f}s)", flush=True)

    (ckpt_root / "SHA256SUMS.txt").write_text("\n".join(f"{h}  {f}/lora_state.pt" for f, h in ckpt_hashes.items()) + "\n", encoding="utf-8")

    oof_img = pd.concat(oof_frames, ignore_index=True).sort_values("image_id").reset_index(drop=True)
    oof_img.to_csv(pred_dir / f"{tag_name}_busbra_image.csv", index=False)
    oof_pat = patient_mean_logit(oof_img).merge(bus_df[["patient_id", "fold"]].drop_duplicates(), on="patient_id", how="left")
    oof_pat.to_csv(pred_dir / f"{tag_name}_busbra_patient.csv", index=False)
    aucs = {"BUS-BRA": float(roc_auc_score(oof_pat["label"], oof_pat["logit"]))}
    print(f"  [{tag_name} BUS-BRA OOF] AUROC={aucs['BUS-BRA']:.4f}", flush=True)

    def eval_ext(sub_df: pd.DataFrame, path_col: str = "image_path") -> tuple[pd.DataFrame, pd.DataFrame]:
        loader = DataLoader(PILImageDataset(sub_df, eval_tf, path_col=path_col), batch_size=64, shuffle=False, num_workers=0)
        per_fold = [infer_lora(m, loader, device).rename(columns={"logit": f"logit_fold{i}", "prob": f"prob_fold{i}"}) for i, m in enumerate(fold_models, 1)]
        merged = per_fold[0][["image_id", "patient_id", "label", "logit_fold1", "prob_fold1"]].copy()
        for i in range(2, 6):
            merged = merged.merge(per_fold[i - 1][["image_id", f"logit_fold{i}", f"prob_fold{i}"]], on="image_id")
        merged["logit"] = merged[[f"logit_fold{i}" for i in range(1, 6)]].mean(axis=1)
        merged["prob"] = 1.0 / (1.0 + np.exp(-np.clip(merged["logit"].to_numpy(), -40.0, 40.0)))
        pat = patient_mean_logit(merged[["image_id", "patient_id", "label", "logit"]])
        return merged, pat

    for cname, tag, pcol in [
        ("BrEaST", "breast", "image_path"),
        ("BUSI-WHU", "whu", "image_path"),
    ]:
        sub = man_df[man_df["cohort"] == cname].reset_index(drop=True)
        im_r, pt_r = eval_ext(sub, path_col=pcol)
        im_r.to_csv(pred_dir / f"{tag_name}_{tag}_image.csv", index=False)
        pt_r.to_csv(pred_dir / f"{tag_name}_{tag}_patient.csv", index=False)
        key = cname if pcol == "image_path" else ""
        aucs[key] = float(roc_auc_score(pt_r["label"], pt_r["logit"]))
        print(f"  [{tag_name} {key}] n_pat={len(pt_r)} | AUROC={aucs[key]:.4f}", flush=True)

    summary = {
        "tag": tag_name,
        "family": family,
        "blocks": list(target_blocks),
        "r": r,
        "alpha": alpha,
        "fold_metrics": fold_metrics,
        "checkpoint_sha256": ckpt_hashes,
        "four_cohort_auroc": aucs,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (pred_dir / f"{tag_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["lp", "lora", "all"], default="all")
    args = ap.parse_args()

    set_all_seeds(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    man_df = pd.read_csv(V1_OUT / "predictions/master_image_manifest.csv")
    splits_df = pd.read_csv(V1_OUT / "predictions/busbra_patient_safe_splits.csv")

    if args.stage in ("lp", "all"):
        feats, meta_df = extract_usfmae_features(man_df, device)
        run_usfmae_lp(feats, meta_df, splits_df)

    if args.stage in ("lora", "all"):
        bus_df = man_df[man_df["cohort"] == "BUS-BRA"]
        bus_pil_cache = {str(p): Image.open(str(p)).convert("RGB") for p in bus_df["image_path"].unique()}
        print(f"[Phase 1] Preloaded {len(bus_pil_cache)} BUS-BRA RGB images into RAM.", flush=True)

        # Primary 6th model: USF-MAE-LoRA (symmetric r=8, blocks 8..11)
        train_eval_lora_family("usfmae_lora", "usfmae", (8, 9, 10, 11), 8, 16, man_df, splits_df, bus_pil_cache, device)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        # Adaptation-depth ladder (conservative LoRA-light: r=4, blocks 10..11) on both FMs
        train_eval_lora_family("usfm_lora_light", "usfm", (10, 11), 4, 8, man_df, splits_df, bus_pil_cache, device)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        train_eval_lora_family("usfmae_lora_light", "usfmae", (10, 11), 4, 8, man_df, splits_df, bus_pil_cache, device)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    print("[Phase 1] Completed requested stage cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
