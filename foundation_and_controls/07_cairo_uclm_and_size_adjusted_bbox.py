#!/usr/bin/env python3
"""P0-4 (Isolated Pure-Public Supplemental Experiment):
Part A: 4th & 5th Pure-Public External Cohorts with 64-bit DCT pHash Contamination Audit
  - External Cohort 4: BUSI_Cairo (Cairo, Egypt; Al-Dhabyani et al. 2020; CC BY 4.0;
    629 lesion-bearing images + masks reconciled vs BUSI.zip / 647; USF-MAE OpenUS-46 SSL exposed,
    strictly unseen for ImageNet, USFM [private corpus unverified], and P0-1/2/3).
  - External Cohort 5: BUS_UCLM_2025 (Spain; Vallez et al. Scientific Data 2025; Siemens ACUSON S2000;
    264 lesion frames across 41 patient-lesion units [17M / 24B]; STRICTLY POST-CURATION UNSEEN by ALL models!).
  Evaluates all 24 models:
    - 6 locked v2.0 primary models (Whole, BBoxFill, FixedBox50)
    - 2 adaptation-depth ladder models (Whole)
    - 9 end-to-end multi-source models (Arms A1/A2/B, Whole)
    - 2 P0-1 ImageNet-ViT controls (LP, LoRA)
    - 2 P0-2 preprocessing-matched controls (EffNetB0-DirectStretch-224, USFM-LoRA-Letterbox-224)
    - 3 P0-3 ROI / high-resolution controls (EffNetB0-Whole384, EffNetB0-BBoxROI20-224, USFM-LoRA-BBoxROI20-224)

Part B: Size-Controlled & Zero-Size-Leakage Fixed-Box BBox-Fill Audit (BrEaST, BUSI-WHU, BUSI_Cairo)
  1. Size-stratified BBox-fill AUROC within physical diameter strata (BrEaST: <10, 10-<20, >=20 mm)
     and mask-area tertiles (BUSI-WHU & BUSI_Cairo: T1, T2, T3).
  2. Multivariable logistic regression:
     - BrEaST: y ~ z_bbox + log_diam_mm + log_rel_area
     - BUSI-WHU & BUSI_Cairo: y ~ z_bbox + log_rel_area
     Persists exact GLM inputs to `part_b_glm_inputs.json` for R 4.5.3 verification.
  3. Zero-Size-Leakage Fixed-Box-50%-Erased counterfactual across all 6 locked v2.0 architectures on
     BrEaST (252), BUSI-WHU (816), and BUSI_Cairo (629).

Part C: Standardized Zero-Scaling Peripheral Synthetic Console-UI Stress Test (BrEaST, BUSI-WHU, BUSI_Cairo)
  Evaluates CNNs (ResNet-50, EfficientNet-B0 via build_v1_cnn_eval_tf), ImageNet ViTs (LP, LoRA),
  Ultrasound FMs (USFM-LP/LoRA, USF-MAE-LP/LoRA), and P0-2 controls (EffNetB0-DirectStretch, USFM-LoRA-Letterbox).
"""
from __future__ import annotations
import os

import argparse
import gc
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
import torch.nn as nn
from PIL import Image
from scipy.fft import dct
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tvm

SUPP_ROOT = Path(os.environ.get("BUS_SUPP_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(SUPP_ROOT))
from common_p0_p2 import (  # noqa: E402
    PROJECT,
    READY_DIR,
    SEED,
    SUPP_OUT,
    USFM_CKPT,
    USFMAE_CKPT,
    V07_DIR,
    V1_OUT,
    V2_OUT,
    EffNetB0Classifier,
    FlexImageDataset,
    ImageNetViTLoRAClassifier,
    USFMAELoRAClassifier,
    USFMLoRAClassifier,
    build_pil_tf,
    build_v1_cnn_eval_tf,
    delong_roc_test,
    get_device,
    infer_lp_from_encoder,
    infer_model_logits,
    load_imagenet_vit_encoder,
    load_pure_public_manifest,
    load_usfm_encoder,
    load_usfm_lp_heads_v03,
    load_usfmae_encoder,
    load_usfmae_lp_heads_v2,
    make_fixed_box_erased_rgb,
    patient_mean_logit,
    set_all_seeds,
)

sys.path.insert(0, str(PROJECT / "analysis/code_release_v1"))
from src.models import ClassifierWrapper, build_classifier  # noqa: E402

DATA_EXT = SUPP_ROOT / "data_external"
OUT_DIR = SUPP_OUT / "p0_4_fifth_cohort"

PRIMARY_6_META = [
    ("resnet50_frozen", "ResNet-50"),
    ("effnetb0_frozen", "EfficientNet-B0"),
    ("usfm_lp", "USFM-LP"),
    ("usfm_lora", "USFM-LoRA"),
    ("usfmae_lp", "USF-MAE-LP"),
    ("usfmae_lora", "USF-MAE-LoRA"),
]


def free_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        torch.mps.empty_cache()


# ==============================================================================
# 64-BIT DCT PERCEPTUAL HASH SCREENING (EXACT V2.0 PROTOCOL, PURE-PUBLIC ONLY)
# ==============================================================================
def compute_phash64(img_path: str | Path) -> np.ndarray:
    """64-bit DCT pHash matching paper1_v2_realbus/00_audit_contamination_and_lock_protocol.py."""
    im = Image.open(str(img_path)).convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float64)
    d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:8, :8].flatten()[1:]  # 63 AC bits excluding DC
    med = float(np.median(low))
    return (low > med).astype(np.uint8)


def phash_compare_sets(
    df_a: pd.DataFrame,
    name_a: str,
    df_b: pd.DataFrame,
    name_b: str,
    hashes_a: np.ndarray | None = None,
    hashes_b: np.ndarray | None = None,
) -> dict:
    ha = hashes_a if hashes_a is not None else np.stack([compute_phash64(p) for p in df_a["image_path"]], axis=0)
    hb = hashes_b if hashes_b is not None else np.stack([compute_phash64(p) for p in df_b["image_path"]], axis=0)
    dists = np.abs(ha[:, None, :].astype(np.int16) - hb[None, :, :].astype(np.int16)).sum(axis=-1)
    flagged_pairs = []
    ii, jj = np.where(dists <= 4)
    for r_i, c_j in zip(ii.tolist(), jj.tolist()):
        flagged_pairs.append({
            "image_id_a": str(df_a.iloc[r_i]["image_id"]),
            "image_id_b": str(df_b.iloc[c_j]["image_id"]),
            "hamming_dist": int(dists[r_i, c_j]),
        })
    return {
        "cohort_a": name_a,
        "cohort_b": name_b,
        "n_a": int(len(ha)),
        "n_b": int(len(hb)),
        "min_hamming_dist": int(dists.min()),
        "n_exact_0": int((dists == 0).sum()),
        "n_near_le4": int((dists <= 4).sum()),
        "n_near_le6": int((dists <= 6).sum()),
        "flagged_pairs_le4": flagged_pairs,
    }


def run_phash_audit(busi_df: pd.DataFrame, uclm_df: pd.DataFrame, man_pure: pd.DataFrame) -> dict:
    existing_cohorts = ["BUS-BRA", "BrEaST", "BUSI-WHU"]
    assert set(man_pure["cohort"].astype(str).unique()) == set(existing_cohorts), "Pure-public cohort mismatch!"
    existing_hashes: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for cn in existing_cohorts:
        sub = man_pure[man_pure["cohort"] == cn].reset_index(drop=True)
        existing_hashes[cn] = (sub, np.stack([compute_phash64(p) for p in sub["image_path"]], axis=0))

    busi_h = np.stack([compute_phash64(p) for p in busi_df["image_path"]], axis=0)
    uclm_h = np.stack([compute_phash64(p) for p in uclm_df["image_path"]], axis=0)

    comparisons: dict[str, dict] = {}
    for cn, (sub, eh) in existing_hashes.items():
        comparisons[f"BUSI_Cairo__vs__{cn}"] = phash_compare_sets(busi_df, "BUSI_Cairo", sub, cn, busi_h, eh)
    for cn, (sub, eh) in existing_hashes.items():
        comparisons[f"BUS_UCLM_2025__vs__{cn}"] = phash_compare_sets(uclm_df, "BUS_UCLM_2025", sub, cn, uclm_h, eh)
    comparisons["BUSI_Cairo__vs__BUS_UCLM_2025"] = phash_compare_sets(
        busi_df, "BUSI_Cairo", uclm_df, "BUS_UCLM_2025", busi_h, uclm_h
    )

    audit = {
        "algorithm": "64bit_dct_32x32_bilinear_ac63_median_hamming",
        "excluded_cohorts": [],
        "screened_existing_cohorts": existing_cohorts,
        "comparisons": comparisons,
        "max_exact_0_across_all": int(max(v["n_exact_0"] for v in comparisons.values())),
        "max_near_le4_across_all": int(max(v["n_near_le4"] for v in comparisons.values())),
        "min_hamming_across_all": int(min(v["min_hamming_dist"] for v in comparisons.values())),
    }
    (OUT_DIR / "phash_new_cohorts_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[P0-4 pHash Audit] min_hamming={audit['min_hamming_across_all']} | near<=4={audit['max_near_le4_across_all']} | exact0={audit['max_exact_0_across_all']}", flush=True)
    return audit


# ==============================================================================
# EXTERNAL COHORTS 4 & 5 MANIFEST PREPARATION & RECONCILIATION
# ==============================================================================
def prepare_busi_manifest() -> tuple[pd.DataFrame, dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "busi_manifest.csv"
    zp = DATA_EXT / "BUSI.zip"
    img_dir = DATA_EXT / "busi_raw/BUSI/images"
    lbl_dir = DATA_EXT / "busi_raw/BUSI/labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    assert zp.is_file(), f"Missing BUSI archive: {zp}"
    with zipfile.ZipFile(zp) as zf:
        all_entries = zf.namelist()
        dir_entries = [n for n in all_entries if n.endswith("/")]
        zip_imgs = sorted(n.split("BUSI/images/", 1)[1] for n in all_entries if not n.endswith("/") and n.startswith("BUSI/images/"))
        zip_lbls = sorted(n.split("BUSI/labels/", 1)[1] for n in all_entries if not n.endswith("/") and n.startswith("BUSI/labels/"))
        assert zip_imgs == zip_lbls, "BUSI.zip images vs labels mismatch!"
        # Recover any pair present in BUSI.zip that might be missing in unpacked dir
        recovered_from_zip = 0
        for fname in zip_imgs:
            ip = img_dir / fname
            lp = lbl_dir / fname
            if not ip.is_file():
                ip.write_bytes(zf.read(f"BUSI/images/{fname}"))
                recovered_from_zip += 1
            if not lp.is_file():
                lp.write_bytes(zf.read(f"BUSI/labels/{fname}"))
                recovered_from_zip += 1

    unpacked_imgs = sorted(p.name for p in img_dir.glob("*.png"))
    unpacked_lbls = sorted(p.name for p in lbl_dir.glob("*.png"))
    matches_100pct = (zip_imgs == unpacked_imgs) and (zip_lbls == unpacked_lbls)

    present_benign_ids: list[int] = []
    present_malignant_ids: list[int] = []
    n_normal_in_zip = sum(1 for n in zip_imgs if n.lower().startswith("normal"))
    n_empty_masks = 0

    rows = []
    for p in sorted(img_dir.glob("*.png")):
        stem = p.stem.lower()
        if stem.startswith("benign"):
            lab = 0
            m_id = re.search(r"(\d+)$", stem)
            if m_id:
                present_benign_ids.append(int(m_id.group(1)))
        elif stem.startswith("malignant"):
            lab = 1
            m_id = re.search(r"(\d+)$", stem)
            if m_id:
                present_malignant_ids.append(int(m_id.group(1)))
        else:
            continue

        mp = lbl_dir / p.name
        assert mp.is_file(), f"Missing BUSI mask for {p.name}"
        m = np.asarray(Image.open(mp))
        m2 = m[..., 0] if m.ndim == 3 else m
        ys, xs = np.where(m2 > 0)
        if len(xs) == 0:
            n_empty_masks += 1
            raise AssertionError(f"Empty BUSI mask: {mp}")
        x0, y0 = int(xs.min()), int(ys.min())
        x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
        # Strict [x, y, w, h] convention matching master_image_manifest.csv & transforms.py
        bbox_str = str([x0, y0, x1 - x0, y1 - y0])
        rel_area = float((m2 > 0).mean())
        rows.append({
            "cohort": "BUSI_Cairo",
            "image_id": f"BUSI_{p.stem}",
            "patient_id": f"BUSI_{p.stem}",
            "label": lab,
            "image_path": str(p),
            "mask_path": str(mp),
            "bbox": bbox_str,
            "rel_mask_area": rel_area,
        })

    df = pd.DataFrame(rows)
    assert len(df) == 629, f"Expected 629 BUSI lesion pairs, got {len(df)}"
    assert int((df["label"] == 0).sum()) == 420 and int((df["label"] == 1).sum()) == 209
    df.to_csv(out_csv, index=False)

    omitted_benign = sorted(set(range(1, 438)) - set(present_benign_ids))
    omitted_malignant = sorted(set(range(1, 211)) - set(present_malignant_ids))
    recon = {
        "zip_path": str(zp),
        "zip_total_entries": int(len(all_entries)),
        "zip_dir_entries": int(len(dir_entries)),
        "zip_n_images": int(len(zip_imgs)),
        "zip_n_labels": int(len(zip_lbls)),
        "unpacked_n_images": int(len(unpacked_imgs)),
        "unpacked_n_labels": int(len(unpacked_lbls)),
        "recovered_from_zip_files": int(recovered_from_zip),
        "zip_matches_unpacked_100pct": bool(matches_100pct),
        "n_recovered_pairs": int(len(df)),
        "n_benign": int((df["label"] == 0).sum()),
        "n_malignant": int((df["label"] == 1).sum()),
        "n_normal_in_zip": int(n_normal_in_zip),
        "n_empty_masks": int(n_empty_masks),
        "original_aldhabyani_2020_counts": {
            "benign": 437,
            "malignant": 210,
            "normal": 133,
            "total_lesion": 647,
            "total_all": 780,
        },
        "omitted_lesion_counts": {
            "benign": int(len(omitted_benign)),
            "malignant": int(len(omitted_malignant)),
            "total_lesion_omitted": int(len(omitted_benign) + len(omitted_malignant)),
        },
        "omitted_benign_ids": omitted_benign,
        "omitted_malignant_ids": omitted_malignant,
        "normal_excluded_count": 133,
        "ssl_exposure_disclosure": (
            "BUSI had unsupervised SSL exposure in USF-MAE (OpenUS-46 / US-43d); "
            "strictly unseen for ImageNet, USFM (unverified private Chinese corpus), and P0-1/2/3 models."
        ),
    }
    (OUT_DIR / "busi_zip_reconciliation.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")
    print(
        f"[P0-4] Prepared BUSI_Cairo manifest: n={len(df)} ({recon['n_malignant']}M / {recon['n_benign']}B), "
        f"omitted={recon['omitted_lesion_counts']['total_lesion_omitted']} + {recon['normal_excluded_count']} normal",
        flush=True,
    )
    return df, recon


def prepare_bus_uclm_manifest() -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pq_path = DATA_EXT / "bus_uclm_2025.parquet"
    assert pq_path.is_file() and pq_path.stat().st_size > 10_000_000, f"Missing BUS-UCLM parquet: {pq_path}"

    out_dir_imgs = DATA_EXT / "bus_uclm_extracted"
    img_out = out_dir_imgs / "images"
    msk_out = out_dir_imgs / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / "bus_uclm_manifest.csv"

    df_pq = pd.read_parquet(pq_path, engine="pyarrow")
    print(f"[P0-4] BUS-UCLM parquet columns: {list(df_pq.columns)}, total_rows={len(df_pq)}", flush=True)

    lesion_pq = df_pq[df_pq["class_label"].isin(["benign", "malignant"])].copy().reset_index(drop=True)
    assert len(lesion_pq) == 264, f"Expected 264 lesion frames in BUS-UCLM, got {len(lesion_pq)}"

    mixed_series = lesion_pq.groupby("patient_id")["class_label"].nunique()
    mixed_patients = set(mixed_series[mixed_series > 1].index.astype(str))
    assert len(mixed_patients) == 5, f"Expected 5 mixed-label patients in BUS-UCLM, got {len(mixed_patients)}"

    label_map = {"benign": 0, "malignant": 1}
    rows = []
    for idx, r in lesion_pq.iterrows():
        cls_lbl = str(r["class_label"])
        lab = label_map[cls_lbl]
        raw_pid = str(r["patient_id"])
        raw_img_id = str(r["image_id"])

        img_obj = r["image"]
        msk_obj = r["mask"]
        img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
        msk_bytes = msk_obj["bytes"] if isinstance(msk_obj, dict) else msk_obj

        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        pil_msk = Image.open(io.BytesIO(msk_bytes))
        fg = np.asarray(pil_msk.convert("L")) > 0
        assert int(fg.sum()) > 0, f"Empty lesion mask in BUS-UCLM row {idx} ({raw_img_id})"

        ip = img_out / f"{raw_img_id}.png"
        mp = msk_out / f"{raw_img_id}_mask.png"
        if not ip.is_file():
            pil_img.save(ip)
        if not mp.is_file():
            Image.fromarray((fg.astype(np.uint8) * 255)).save(mp)

        ys, xs = np.where(fg)
        x0, y0 = int(xs.min()), int(ys.min())
        x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
        # Strict [x, y, w, h] convention
        bbox_str = str([x0, y0, x1 - x0, y1 - y0])

        unit_pid = f"UCLM_{raw_pid}_{'M' if lab == 1 else 'B'}" if raw_pid in mixed_patients else f"UCLM_{raw_pid}"
        rows.append({
            "cohort": "BUS_UCLM_2025",
            "image_id": f"UCLM_{raw_img_id}",
            "patient_id": unit_pid,
            "raw_patient_id": raw_pid,
            "label": lab,
            "image_path": str(ip),
            "mask_path": str(mp),
            "bbox": bbox_str,
            "rel_mask_area": float(fg.mean()),
            "has_doppler": bool(r["has_doppler"]),
            "has_marks": bool(r["has_marks"]),
            "has_combined": bool(r["has_combined"]),
            "resolution": str(r["resolution"]),
        })

    df = pd.DataFrame(rows)
    assert df.groupby("patient_id")["label"].nunique().max() == 1, "Patient-lesion units must be single-label!"
    n_pat = int(df["patient_id"].nunique())
    pat_agg = df.groupby("patient_id")["label"].first()
    n_mal_u = int((pat_agg == 1).sum())
    n_ben_u = int((pat_agg == 0).sum())
    assert len(df) == 264 and n_pat == 41 and n_mal_u == 17 and n_ben_u == 24, (
        f"Unexpected BUS-UCLM counts: frames={len(df)}, units={n_pat} ({n_mal_u}M/{n_ben_u}B)"
    )
    df.to_csv(out_csv, index=False)
    print(
        f"[P0-4] Prepared BUS_UCLM_2025 manifest: {len(df)} lesion frames across {n_pat} patient-lesion units "
        f"({n_mal_u}M / {n_ben_u}B; mixed-label patients split={len(mixed_patients)})",
        flush=True,
    )
    return df


# ==============================================================================
# LOCKED MODEL LOADERS (RESPECTING EFFNET KEY & CNN/PIL TRANSFORM DISTINCTION)
# ==============================================================================
class FixedBox50Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, tf, is_pil: bool = True) -> None:
        self.df = df.reset_index(drop=True)
        self.tf = tf
        self.is_pil = is_pil

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        arr = make_fixed_box_erased_rgb(str(r["image_path"]), str(r["mask_path"]), box_frac=0.50)
        if self.is_pil:
            img_out = self.tf(Image.fromarray(arr))
        else:
            img_out = self.tf(image=arr)["image"]
        return {
            "image": img_out,
            "label": int(r["label"]),
            "image_id": str(r["image_id"]),
            "patient_id": str(r["patient_id"]),
        }


def materialize_batches(ds: Dataset, batch_size: int = 64) -> list[dict]:
    """Pre-materialize preprocessed tensor batches once in CPU RAM (zero redundant PNG/PIL/UI work)."""
    return list(DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0))


def _aggregate_fold_frames(per_fold: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = per_fold[0][["image_id", "patient_id", "label"]].copy()
    for i, df_f in enumerate(per_fold, 1):
        merged[f"logit_fold{i}"] = df_f[f"logit_fold{i}"].to_numpy()
    fcols = [f"logit_fold{i}" for i in range(1, len(per_fold) + 1)]
    merged["logit"] = merged[fcols].mean(axis=1)
    merged["prob"] = 1.0 / (1.0 + np.exp(-np.clip(merged["logit"].to_numpy(), -40.0, 40.0)))
    return merged, patient_mean_logit(merged)


def infer_state_dict_5fold(
    model: nn.Module,
    ckpt_paths: list[Path],
    batches_list: list[list[dict]],
    device: torch.device,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Run 5-fold ensemble inference using a single model instance on MPS (bit-exact)."""
    per_batch_folds: list[list[pd.DataFrame]] = [[] for _ in batches_list]
    model = model.to(device).eval()
    for fold_idx, ckpt in enumerate(ckpt_paths, 1):
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.to(device).eval()
        for b_i, batches in enumerate(batches_list):
            df_f = infer_model_logits(model, batches, device).rename(columns={"logit": f"logit_fold{fold_idx}"})
            per_batch_folds[b_i].append(df_f)
    return [_aggregate_fold_frames(pf) for pf in per_batch_folds]


def infer_lora_5fold(
    model: nn.Module,
    ckpt_paths: list[Path],
    batches_list: list[list[dict]],
    device: torch.device,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Run 5-fold LoRA ensemble inference using one frozen backbone instance on MPS (bit-exact)."""
    expected_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    per_batch_folds: list[list[pd.DataFrame]] = [[] for _ in batches_list]
    model = model.to(device).eval()
    for fold_idx, ckpt in enumerate(ckpt_paths, 1):
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        tsd = saved["trainable_state_dict"]
        assert set(tsd.keys()) == expected_keys, f"LoRA trainable key mismatch in {ckpt}"
        model.load_trainable_state_dict(tsd)
        model.eval()
        for b_i, batches in enumerate(batches_list):
            df_f = infer_model_logits(model, batches, device).rename(columns={"logit": f"logit_fold{fold_idx}"})
            per_batch_folds[b_i].append(df_f)
    return [_aggregate_fold_frames(pf) for pf in per_batch_folds]


def make_v2_resnet50() -> nn.Module:
    return ClassifierWrapper(build_classifier("resnet50", num_classes=1, pretrained=False), num_classes=1)


def make_v2_effnet() -> nn.Module:
    m = tvm.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m


def _fold_ckpts(root: Path, fname: str) -> list[Path]:
    paths = [root / f"fold{k}/{fname}" for k in range(1, 6)]
    for p in paths:
        assert p.is_file(), f"Missing checkpoint: {p}"
    return paths


# ==============================================================================
# PART A: 24-MODEL UNIFIED EVALUATION ON BUSI_CAIRO & BUS_UCLM_2025
# ==============================================================================
def eval_all_models_on_cohort(
    df_coh: pd.DataFrame,
    cname: str,
    locks_v2: dict,
    device: torch.device,
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all 24 models on an external cohort:
    6 v2.0 primary + 2 depth ladder + 9 multi-source + 2 P0-1 + 2 P0-2 + 3 P0-3.
    Returns (summary_rows, uni_6model_df, all_models_patient_df, bbox_fill_6m_df, fixed_box50_6m_df).
    """
    t_coh = time.time()
    cnn_tf = build_v1_cnn_eval_tf(224)
    pil_stretch_224 = build_pil_tf(224, mode="stretch", train=False)
    pil_letter_224 = build_pil_tf(224, mode="letterbox", train=False)
    pil_letter_384 = build_pil_tf(384, mode="letterbox", train=False)

    results: list[dict] = []
    uni_cols: dict[str, np.ndarray] = {}
    all_pat_frames: list[pd.DataFrame] = []
    bbox_pat_frames: list[pd.DataFrame] = []
    fb_pat_frames: list[pd.DataFrame] = []

    base_pat = (
        df_coh.groupby("patient_id", as_index=False)
        .agg(label=("label", "first"), n_frames=("image_id", "size"), rel_mask_area=("rel_mask_area", "mean"))
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    key_to_label = dict(PRIMARY_6_META)

    def record(
        mkey: str,
        mlabel: str,
        group: str,
        pat_whole: pd.DataFrame,
        pat_bbox: pd.DataFrame | None = None,
        pat_fb: pd.DataFrame | None = None,
    ) -> None:
        auc_w = float(roc_auc_score(pat_whole["label"], pat_whole["logit"]))
        auc_bb = float(roc_auc_score(pat_bbox["label"], pat_bbox["logit"])) if pat_bbox is not None else None
        auc_fb = float(roc_auc_score(pat_fb["label"], pat_fb["logit"])) if pat_fb is not None else None
        results.append({
            "cohort": cname,
            "n_units": int(len(pat_whole)),
            "n_malignant": int((pat_whole["label"] == 1).sum()),
            "n_benign": int((pat_whole["label"] == 0).sum()),
            "group": group,
            "model_key": mkey,
            "model_label": mlabel,
            "auroc_whole": auc_w,
            "auroc_bbox_fill": auc_bb,
            "auroc_fixed_box50": auc_fb,
        })
        pw_s = pat_whole.copy()
        pw_s.insert(0, "cohort", cname)
        pw_s.insert(1, "group", group)
        pw_s.insert(2, "model_key", mkey)
        pw_s.insert(3, "model", mkey)
        pw_s.insert(4, "model_label", mlabel)
        all_pat_frames.append(pw_s)

        if group == "v2_primary_6":
            z = pat_whole.set_index("patient_id").loc[base_pat["patient_id"], "logit"].to_numpy(dtype=np.float64)
            lk = locks_v2[mkey]
            t_dev = float(lk["temperature_T"])
            platt_a = float(lk["platt_a"])
            platt_b = float(lk["platt_b"])
            uni_cols[f"logit_{mkey}"] = z
            uni_cols[f"prob_raw_{mkey}"] = expit(np.clip(z, -40.0, 40.0))
            uni_cols[f"prob_temp_locked_{mkey}"] = expit(np.clip(z / t_dev, -40.0, 40.0))
            uni_cols[f"prob_platt_oof_{mkey}"] = expit(np.clip(platt_a + platt_b * z, -40.0, 40.0))

            if pat_bbox is not None:
                pb_s = pat_bbox.copy()
                pb_s.insert(0, "cohort", cname)
                pb_s.insert(1, "model_key", mkey)
                pb_s.insert(2, "model", key_to_label[mkey])
                bbox_pat_frames.append(pb_s)
            if pat_fb is not None:
                pf_s = pat_fb.copy()
                pf_s.insert(0, "cohort", cname)
                pf_s.insert(1, "model_key", mkey)
                pf_s.insert(2, "model", key_to_label[mkey])
                fb_pat_frames.append(pf_s)

        bb_s = f"{auc_bb:.3f}" if auc_bb is not None else "  N/A"
        fb_s = f"{auc_fb:.3f}" if auc_fb is not None else "  N/A"
        print(f"  [{cname}] {mlabel:32s} | Whole={auc_w:.3f} | BBoxFill={bb_s} | FixedBox50={fb_s}", flush=True)

    ms_ckpt_root = V2_OUT / "multisource/checkpoints"

    # --- Group A: v2.0 CNNs (build_v1_cnn_eval_tf + is_pil=False) ---
    b_cnn = materialize_batches(FlexImageDataset(df_coh, cnn_tf, mode="whole", is_pil=False), batch_size=64)
    b_cnn_bbox = materialize_batches(FlexImageDataset(df_coh, cnn_tf, mode="bbox_fill", is_pil=False), batch_size=64)
    b_cnn_fb = materialize_batches(FixedBox50Dataset(df_coh, cnn_tf, is_pil=False), batch_size=64)

    r50 = make_v2_resnet50()
    (_, pw), (_, pbb), (_, pfb) = infer_state_dict_5fold(r50, _fold_ckpts(READY_DIR / "b3_resnet50", "model.pt"), [b_cnn, b_cnn_bbox, b_cnn_fb], device)
    record("resnet50_frozen", "ResNet-50 (S0)", "v2_primary_6", pw, pbb, pfb)
    del r50
    free_mps()

    eff = make_v2_effnet()
    (_, pw), (_, pbb), (_, pfb) = infer_state_dict_5fold(eff, _fold_ckpts(V1_OUT / "checkpoints/effnet_b0_b3", "model.pt"), [b_cnn, b_cnn_bbox, b_cnn_fb], device)
    record("effnetb0_frozen", "EfficientNet-B0 (S0)", "v2_primary_6", pw, pbb, pfb)
    for arm in ["A1", "A2", "B"]:
        ((_, pw),) = infer_state_dict_5fold(eff, _fold_ckpts(ms_ckpt_root / f"effnet_{arm}", "state.pt"), [b_cnn], device)
        record(f"ms_effnet_{arm}", f"MultiSrc EffNet-{arm}", "v2_multisource", pw)
    del eff, b_cnn, b_cnn_bbox, b_cnn_fb
    free_mps()

    # --- Group B: PIL-224 Stretch/BBox/FixedBox50/Letterbox/ROI20 ---
    b_pil_stretch = materialize_batches(FlexImageDataset(df_coh, pil_stretch_224, mode="whole", is_pil=True), batch_size=64)
    b_pil_bbox = materialize_batches(FlexImageDataset(df_coh, pil_stretch_224, mode="bbox_fill", is_pil=True), batch_size=64)
    b_pil_fb = materialize_batches(FixedBox50Dataset(df_coh, pil_stretch_224, is_pil=True), batch_size=64)
    b_pil_letter = materialize_batches(FlexImageDataset(df_coh, pil_letter_224, mode="whole", is_pil=True), batch_size=64)
    b_pil_roi20 = materialize_batches(FlexImageDataset(df_coh, pil_stretch_224, mode="roi_margin20", is_pil=True), batch_size=64)

    # USFM-LP (v2 locked U1_fold{k}.joblib from v0.3 zip)
    enc_usfm = load_usfm_encoder(USFM_CKPT, device=device)
    heads_usfm = load_usfm_lp_heads_v03()
    _, pw = infer_lp_from_encoder(enc_usfm, heads_usfm, b_pil_stretch, device)
    _, pbb = infer_lp_from_encoder(enc_usfm, heads_usfm, b_pil_bbox, device)
    _, pfb = infer_lp_from_encoder(enc_usfm, heads_usfm, b_pil_fb, device)
    record("usfm_lp", "USFM-LP (S0)", "v2_primary_6", pw, pbb, pfb)
    del enc_usfm
    free_mps()

    # USFM-LoRA (blocks 8..11, r=8, alpha=16): S0 + MultiSrc A1/A2/B + P0-2 Letterbox + P0-3 ROI20 (1 backbone load!)
    usfm_lo = USFMLoRAClassifier(USFM_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
    (_, pw), (_, pbb), (_, pfb) = infer_lora_5fold(usfm_lo, _fold_ckpts(V1_OUT / "checkpoints/usfm_lora", "lora_state.pt"), [b_pil_stretch, b_pil_bbox, b_pil_fb], device)
    record("usfm_lora", "USFM-LoRA (S0)", "v2_primary_6", pw, pbb, pfb)
    for arm in ["A1", "A2", "B"]:
        ((_, pw),) = infer_lora_5fold(usfm_lo, _fold_ckpts(ms_ckpt_root / f"usfm_lora_{arm}", "state.pt"), [b_pil_stretch], device)
        record(f"ms_usfm_lora_{arm}", f"MultiSrc USFM-LoRA-{arm}", "v2_multisource", pw)
    ((_, pw),) = infer_lora_5fold(usfm_lo, _fold_ckpts(SUPP_OUT / "p0_2_preprocessing_matched/checkpoints/usfm_lora_letterbox", "lora_state.pt"), [b_pil_letter], device)
    record("usfm_lora_letterbox", "USFM-LoRA-Letterbox (P0-2)", "p0_2_controls", pw)
    ((_, pw),) = infer_lora_5fold(usfm_lo, _fold_ckpts(SUPP_OUT / "p0_3_roi_and_highres384/checkpoints/usfm_lora_bbox_roi20_224", "lora_state.pt"), [b_pil_roi20], device)
    record("usfm_lora_bbox_roi20_224", "USFM-LoRA-BBoxROI20 (P0-3)", "p0_3_controls", pw)
    del usfm_lo, b_pil_letter
    free_mps()

    # USFM-LoRA-light (blocks 10..11, r=4, alpha=8)
    usfm_ll = USFMLoRAClassifier(USFM_CKPT, target_blocks=(10, 11), r=4, alpha=8, dropout=0.05)
    ((_, pw),) = infer_lora_5fold(usfm_ll, _fold_ckpts(V2_OUT / "checkpoints/usfm_lora_light", "lora_state.pt"), [b_pil_stretch], device)
    record("usfm_lora_light", "USFM-LoRA-light (Ladder)", "v2_depth_ladder", pw)
    del usfm_ll
    free_mps()

    # USF-MAE-LP (v2 locked fold{k}.joblib)
    enc_mae = load_usfmae_encoder(USFMAE_CKPT, device=device)
    heads_mae = load_usfmae_lp_heads_v2()
    _, pw = infer_lp_from_encoder(enc_mae, heads_mae, b_pil_stretch, device)
    _, pbb = infer_lp_from_encoder(enc_mae, heads_mae, b_pil_bbox, device)
    _, pfb = infer_lp_from_encoder(enc_mae, heads_mae, b_pil_fb, device)
    record("usfmae_lp", "USF-MAE-LP (S0)", "v2_primary_6", pw, pbb, pfb)
    del enc_mae
    free_mps()

    # USF-MAE-LoRA (blocks 8..11, r=8, alpha=16): S0 + MultiSrc A1/A2/B (1 backbone load!)
    mae_lo = USFMAELoRAClassifier(USFMAE_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
    (_, pw), (_, pbb), (_, pfb) = infer_lora_5fold(mae_lo, _fold_ckpts(V2_OUT / "checkpoints/usfmae_lora", "lora_state.pt"), [b_pil_stretch, b_pil_bbox, b_pil_fb], device)
    record("usfmae_lora", "USF-MAE-LoRA (S0)", "v2_primary_6", pw, pbb, pfb)
    for arm in ["A1", "A2", "B"]:
        ((_, pw),) = infer_lora_5fold(mae_lo, _fold_ckpts(ms_ckpt_root / f"usfmae_lora_{arm}", "state.pt"), [b_pil_stretch], device)
        record(f"ms_usfmae_lora_{arm}", f"MultiSrc USF-MAE-LoRA-{arm}", "v2_multisource", pw)
    del mae_lo, b_pil_bbox, b_pil_fb
    free_mps()

    # USF-MAE-LoRA-light (blocks 10..11, r=4, alpha=8)
    mae_ll = USFMAELoRAClassifier(USFMAE_CKPT, target_blocks=(10, 11), r=4, alpha=8, dropout=0.05)
    ((_, pw),) = infer_lora_5fold(mae_ll, _fold_ckpts(V2_OUT / "checkpoints/usfmae_lora_light", "lora_state.pt"), [b_pil_stretch], device)
    record("usfmae_lora_light", "USF-MAE-LoRA-light (Ladder)", "v2_depth_ladder", pw)
    del mae_ll
    free_mps()

    # P0-1 Controls: ImageNet-ViT-LP & ImageNet-ViT-LoRA
    p01_lp = SUPP_OUT / "p0_1_imagenet_vit/checkpoints/imagenet_vit_lp/heads_5fold.joblib"
    assert p01_lp.is_file(), f"Missing P0-1 LP checkpoint: {p01_lp}"
    enc_iv = load_imagenet_vit_encoder(device=device)
    _, pw = infer_lp_from_encoder(enc_iv, joblib.load(p01_lp), b_pil_stretch, device)
    record("imagenet_vit_lp", "ImageNet-ViT-LP (P0-1)", "p0_1_controls", pw)
    del enc_iv
    free_mps()

    iv_lo = ImageNetViTLoRAClassifier((8, 9, 10, 11), 8, 16, 0.05)
    ((_, pw),) = infer_lora_5fold(iv_lo, _fold_ckpts(SUPP_OUT / "p0_1_imagenet_vit/checkpoints/imagenet_vit_lora", "lora_state.pt"), [b_pil_stretch], device)
    record("imagenet_vit_lora", "ImageNet-ViT-LoRA (P0-1)", "p0_1_controls", pw)
    del iv_lo
    free_mps()

    # P0-2 & P0-3 EffNetB0Classifier Controls: DirectStretch, BBoxROI20, Whole384
    b_pil_384 = materialize_batches(FlexImageDataset(df_coh, pil_letter_384, mode="whole", is_pil=True), batch_size=32)
    p0_eff = EffNetB0Classifier()
    ((_, pw),) = infer_state_dict_5fold(p0_eff, _fold_ckpts(SUPP_OUT / "p0_2_preprocessing_matched/checkpoints/effnetb0_direct_stretch", "model_state.pt"), [b_pil_stretch], device)
    record("effnetb0_direct_stretch", "EffNetB0-DirectStretch (P0-2)", "p0_2_controls", pw)
    ((_, pw),) = infer_state_dict_5fold(p0_eff, _fold_ckpts(SUPP_OUT / "p0_3_roi_and_highres384/checkpoints/effnetb0_whole_384", "model_state.pt"), [b_pil_384], device)
    record("effnetb0_whole_384", "EffNetB0-Whole384 (P0-3)", "p0_3_controls", pw)
    ((_, pw),) = infer_state_dict_5fold(p0_eff, _fold_ckpts(SUPP_OUT / "p0_3_roi_and_highres384/checkpoints/effnetb0_bbox_roi20_224", "model_state.pt"), [b_pil_roi20], device)
    record("effnetb0_bbox_roi20_224", "EffNetB0-BBoxROI20 (P0-3)", "p0_3_controls", pw)
    del p0_eff, b_pil_stretch, b_pil_roi20, b_pil_384
    free_mps()

    assert len(results) == 24, f"Expected 24 evaluated models on {cname}, got {len(results)}"
    print(f"[P0-4 Part A] Finished all 24 models on {cname} in {time.time() - t_coh:.1f}s", flush=True)

    uni_df = base_pat.copy()
    for col, vals in uni_cols.items():
        uni_df[col] = vals
    all_pat_df = pd.concat(all_pat_frames, ignore_index=True)
    bbox_df = pd.concat(bbox_pat_frames, ignore_index=True)
    fb_df = pd.concat(fb_pat_frames, ignore_index=True)
    return results, uni_df, all_pat_df, bbox_df, fb_df


# ==============================================================================
# PART B: SIZE-CONTROLLED & FIXED-BOX-50% AUDIT (BrEaST, BUSI-WHU, BUSI_Cairo)
# ==============================================================================
def run_size_controlled_and_fixed_box_audit(
    man_pure: pd.DataFrame,
    busi_df: pd.DataFrame,
    busi_bbox_df: pd.DataFrame,
    busi_fb_df: pd.DataFrame,
    device: torch.device,
) -> dict:
    t0 = time.time()
    mb_logits = pd.read_csv(V2_OUT / "predictions/mode_b_patient_logits_v2.csv")
    br_v07 = pd.read_csv(V07_DIR / "derived_preds/breast_b3_lesion_unified.csv")
    br_v07["patient_id"] = br_v07["CaseID"].astype(str)
    uni_v2 = pd.read_csv(V2_OUT / "predictions/unified_6model_patient_predictions_v2.csv")

    strat_rows: list[dict] = []
    adj_rows: list[dict] = []
    glm_inputs: dict[str, dict] = {}

    # 1a. BrEaST (252): y ~ z_bbox + log_diam_mm + log_rel_area
    br_bb = mb_logits[(mb_logits["cohort"] == "BrEaST") & (mb_logits["mode"] == "bbox_fill")].copy()
    br_bb["patient_id"] = br_bb["patient_id"].astype(str)
    br_m = br_bb.merge(br_v07[["patient_id", "max_diam_mm", "label"]], on="patient_id", suffixes=("", "_v07"))
    br_area = uni_v2[uni_v2["cohort"] == "BrEaST"][["pid_str", "rel_mask_area"]].rename(columns={"pid_str": "patient_id"})
    br_area["patient_id"] = br_area["patient_id"].astype(str)
    br_m = br_m.merge(br_area, on="patient_id", how="inner")

    # 1b. BUSI-WHU (816): y ~ z_bbox + log_rel_area
    whu_bb = mb_logits[(mb_logits["cohort"] == "BUSI-WHU") & (mb_logits["mode"] == "bbox_fill")].copy()
    whu_bb["patient_id"] = whu_bb["patient_id"].astype(str)
    whu_area = uni_v2[uni_v2["cohort"] == "BUSI-WHU"][["pid_str", "rel_mask_area"]].rename(columns={"pid_str": "patient_id"})
    whu_area["patient_id"] = whu_area["patient_id"].astype(str)
    whu_m = whu_bb.merge(whu_area, on="patient_id", how="inner")
    whu_q33, whu_q67 = np.nanpercentile(whu_m[["patient_id", "rel_mask_area"]].drop_duplicates()["rel_mask_area"], [33.33, 66.67])

    # 1c. BUSI_Cairo (629): y ~ z_bbox + log_rel_area
    busi_area = busi_df[["patient_id", "rel_mask_area"]].copy()
    busi_area["patient_id"] = busi_area["patient_id"].astype(str)
    busi_m = busi_bbox_df.copy()
    busi_m["patient_id"] = busi_m["patient_id"].astype(str)
    busi_m = busi_m.merge(busi_area, on="patient_id", how="inner")
    busi_q33, busi_q67 = np.nanpercentile(busi_area["rel_mask_area"], [33.33, 66.67])

    for mkey, mlabel in PRIMARY_6_META:
        # --- BrEaST ---
        sb = br_m[br_m["model"] == mlabel].sort_values("patient_id").reset_index(drop=True)
        assert len(sb) == 252, f"BrEaST bbox_fill count mismatch for {mlabel}: {len(sb)}"
        for slbl, mask in [
            ("BrEaST <10 mm", sb["max_diam_mm"] < 10.0),
            ("BrEaST 10-<20 mm", (sb["max_diam_mm"] >= 10.0) & (sb["max_diam_mm"] < 20.0)),
            ("BrEaST >=20 mm", sb["max_diam_mm"] >= 20.0),
        ]:
            sub = sb[mask]
            strat_rows.append({
                "cohort": "BrEaST", "stratum": slbl, "model_key": mkey, "model": mlabel,
                "n": int(len(sub)), "n_mal": int((sub["label"] == 1).sum()),
                "bbox_fill_auroc": float(roc_auc_score(sub["label"], sub["logit"])),
            })
        y_b = sb["label"].to_numpy(dtype=float)
        z_b = (sb["logit"].to_numpy(dtype=np.float64) - sb["logit"].mean()) / max(1e-8, float(sb["logit"].std()))
        log_d = np.log(np.clip(sb["max_diam_mm"].to_numpy(dtype=np.float64), 0.5, None))
        log_a = np.log(np.clip(sb["rel_mask_area"].to_numpy(dtype=np.float64), 1e-5, None))
        X_b_size = np.column_stack([log_d, log_a])
        X_b_full = np.column_stack([z_b, log_d, log_a])
        m_size = sm.Logit(y_b, sm.add_constant(X_b_size)).fit(disp=False)
        m_full = sm.Logit(y_b, sm.add_constant(X_b_full)).fit(disp=False)
        unadj_b = float(roc_auc_score(y_b, z_b))
        size_only_b = float(roc_auc_score(y_b, m_size.predict()))
        size_plus_b = float(roc_auc_score(y_b, m_full.predict()))
        adj_or_b = float(np.exp(m_full.params[1]))
        wald_p_b = float(m_full.pvalues[1])
        adj_rows.append({
            "cohort": "BrEaST", "model_key": mkey, "model": mlabel,
            "bbox_fill_unadj_auroc": unadj_b,
            "size_only_auroc": size_only_b,
            "size_plus_bbox_auroc": size_plus_b,
            "adj_or_per_sd_bbox": adj_or_b,
            "adj_wald_p": wald_p_b,
        })
        glm_inputs[f"BrEaST__{mkey}"] = {
            "cohort": "BrEaST",
            "model_key": mkey,
            "model_label": mlabel,
            "patient_ids": sb["patient_id"].astype(str).tolist(),
            "y": [int(v) for v in y_b],
            "covariate_names": ["z_bbox", "log_diam_mm", "log_rel_area"],
            "X": X_b_full.tolist(),
            "py_bbox_fill_unadj_auroc": unadj_b,
            "py_size_only_auroc": size_only_b,
            "py_size_plus_bbox_auroc": size_plus_b,
            "py_adj_or": adj_or_b,
            "py_wald_p": wald_p_b,
        }

        # --- BUSI-WHU ---
        sw = whu_m[whu_m["model"] == mlabel].sort_values("patient_id").reset_index(drop=True)
        assert len(sw) == 816, f"BUSI-WHU bbox_fill count mismatch for {mlabel}: {len(sw)}"
        for slbl, mask in [
            ("WHU Area T1 (small)", sw["rel_mask_area"] <= whu_q33),
            ("WHU Area T2 (mid)", (sw["rel_mask_area"] > whu_q33) & (sw["rel_mask_area"] <= whu_q67)),
            ("WHU Area T3 (large)", sw["rel_mask_area"] > whu_q67),
        ]:
            sub = sw[mask]
            strat_rows.append({
                "cohort": "BUSI-WHU", "stratum": slbl, "model_key": mkey, "model": mlabel,
                "n": int(len(sub)), "n_mal": int((sub["label"] == 1).sum()),
                "bbox_fill_auroc": float(roc_auc_score(sub["label"], sub["logit"])),
            })
        y_w = sw["label"].to_numpy(dtype=float)
        zw_std = (sw["logit"].to_numpy(dtype=np.float64) - sw["logit"].mean()) / max(1e-8, float(sw["logit"].std()))
        log_aw = np.log(np.clip(sw["rel_mask_area"].to_numpy(dtype=np.float64), 1e-5, None))
        X_w_full = np.column_stack([zw_std, log_aw])
        mw_size = sm.Logit(y_w, sm.add_constant(log_aw)).fit(disp=False)
        mw_full = sm.Logit(y_w, sm.add_constant(X_w_full)).fit(disp=False)
        unadj_w = float(roc_auc_score(y_w, zw_std))
        size_only_w = float(roc_auc_score(y_w, mw_size.predict()))
        size_plus_w = float(roc_auc_score(y_w, mw_full.predict()))
        adj_or_w = float(np.exp(mw_full.params[1]))
        wald_p_w = float(mw_full.pvalues[1])
        adj_rows.append({
            "cohort": "BUSI-WHU", "model_key": mkey, "model": mlabel,
            "bbox_fill_unadj_auroc": unadj_w,
            "size_only_auroc": size_only_w,
            "size_plus_bbox_auroc": size_plus_w,
            "adj_or_per_sd_bbox": adj_or_w,
            "adj_wald_p": wald_p_w,
        })
        glm_inputs[f"BUSI-WHU__{mkey}"] = {
            "cohort": "BUSI-WHU",
            "model_key": mkey,
            "model_label": mlabel,
            "patient_ids": sw["patient_id"].astype(str).tolist(),
            "y": [int(v) for v in y_w],
            "covariate_names": ["z_bbox", "log_rel_area"],
            "X": X_w_full.tolist(),
            "py_bbox_fill_unadj_auroc": unadj_w,
            "py_size_only_auroc": size_only_w,
            "py_size_plus_bbox_auroc": size_plus_w,
            "py_adj_or": adj_or_w,
            "py_wald_p": wald_p_w,
        }

        # --- BUSI_Cairo ---
        sc = busi_m[busi_m["model_key"] == mkey].sort_values("patient_id").reset_index(drop=True)
        assert len(sc) == 629, f"BUSI_Cairo bbox_fill count mismatch for {mlabel}: {len(sc)}"
        for slbl, mask in [
            ("BUSI Area T1 (small)", sc["rel_mask_area"] <= busi_q33),
            ("BUSI Area T2 (mid)", (sc["rel_mask_area"] > busi_q33) & (sc["rel_mask_area"] <= busi_q67)),
            ("BUSI Area T3 (large)", sc["rel_mask_area"] > busi_q67),
        ]:
            sub = sc[mask]
            strat_rows.append({
                "cohort": "BUSI_Cairo", "stratum": slbl, "model_key": mkey, "model": mlabel,
                "n": int(len(sub)), "n_mal": int((sub["label"] == 1).sum()),
                "bbox_fill_auroc": float(roc_auc_score(sub["label"], sub["logit"])),
            })
        y_c = sc["label"].to_numpy(dtype=float)
        zc_std = (sc["logit"].to_numpy(dtype=np.float64) - sc["logit"].mean()) / max(1e-8, float(sc["logit"].std()))
        log_ac = np.log(np.clip(sc["rel_mask_area"].to_numpy(dtype=np.float64), 1e-5, None))
        X_c_full = np.column_stack([zc_std, log_ac])
        mc_size = sm.Logit(y_c, sm.add_constant(log_ac)).fit(disp=False)
        mc_full = sm.Logit(y_c, sm.add_constant(X_c_full)).fit(disp=False)
        unadj_c = float(roc_auc_score(y_c, zc_std))
        size_only_c = float(roc_auc_score(y_c, mc_size.predict()))
        size_plus_c = float(roc_auc_score(y_c, mc_full.predict()))
        adj_or_c = float(np.exp(mc_full.params[1]))
        wald_p_c = float(mc_full.pvalues[1])
        adj_rows.append({
            "cohort": "BUSI_Cairo", "model_key": mkey, "model": mlabel,
            "bbox_fill_unadj_auroc": unadj_c,
            "size_only_auroc": size_only_c,
            "size_plus_bbox_auroc": size_plus_c,
            "adj_or_per_sd_bbox": adj_or_c,
            "adj_wald_p": wald_p_c,
        })
        glm_inputs[f"BUSI_Cairo__{mkey}"] = {
            "cohort": "BUSI_Cairo",
            "model_key": mkey,
            "model_label": mlabel,
            "patient_ids": sc["patient_id"].astype(str).tolist(),
            "y": [int(v) for v in y_c],
            "covariate_names": ["z_bbox", "log_rel_area"],
            "X": X_c_full.tolist(),
            "py_bbox_fill_unadj_auroc": unadj_c,
            "py_size_only_auroc": size_only_c,
            "py_size_plus_bbox_auroc": size_plus_c,
            "py_adj_or": adj_or_c,
            "py_wald_p": wald_p_c,
        }

    # 2. Zero-Size-Leakage Fixed-Box-50%-Erased across all 6 locked v2.0 models on BrEaST, BUSI-WHU, & BUSI_Cairo
    cnn_tf = build_v1_cnn_eval_tf(224)
    pil_tf = build_pil_tf(224, mode="stretch", train=False)

    fb_pat_frames: list[pd.DataFrame] = [busi_fb_df.copy()]
    fb_rows: list[dict] = []

    for mk, mname in PRIMARY_6_META:
        busi_sub = busi_fb_df[busi_fb_df["model_key"] == mk]
        auc_busi_fb = float(roc_auc_score(busi_sub["label"], busi_sub["logit"]))
        fb_rows.append({"cohort": "BUSI_Cairo", "model_key": mk, "model": mname, "fixed_box50_auroc": auc_busi_fb})
        print(f"  [FixedBox50 Zero-Size-Leak] {'BUSI_Cairo':10s} | {mname:15s} | AUROC={auc_busi_fb:.3f}", flush=True)

    def _record_fb(cn: str, mk: str, mname: str, pat: pd.DataFrame) -> None:
        auc_fb = float(roc_auc_score(pat["label"], pat["logit"]))
        fb_rows.append({"cohort": cn, "model_key": mk, "model": mname, "fixed_box50_auroc": auc_fb})
        pat_out = pat.copy()
        pat_out.insert(0, "cohort", cn)
        pat_out.insert(1, "model_key", mk)
        pat_out.insert(2, "model", mname)
        fb_pat_frames.append(pat_out)
        print(f"  [FixedBox50 Zero-Size-Leak] {cn:10s} | {mname:15s} | AUROC={auc_fb:.3f}", flush=True)

    br_sub = man_pure[man_pure["cohort"] == "BrEaST"].reset_index(drop=True)
    whu_sub = man_pure[man_pure["cohort"] == "BUSI-WHU"].reset_index(drop=True)

    # CNN FixedBox50 (materialize once, free after CNNs)
    fb_cnn_list = [
        materialize_batches(FixedBox50Dataset(br_sub, cnn_tf, is_pil=False), batch_size=64),
        materialize_batches(FixedBox50Dataset(whu_sub, cnn_tf, is_pil=False), batch_size=64),
    ]
    r50 = make_v2_resnet50()
    (_, p_br), (_, p_whu) = infer_state_dict_5fold(r50, _fold_ckpts(READY_DIR / "b3_resnet50", "model.pt"), fb_cnn_list, device)
    _record_fb("BrEaST", "resnet50_frozen", "ResNet-50", p_br)
    _record_fb("BUSI-WHU", "resnet50_frozen", "ResNet-50", p_whu)
    del r50
    free_mps()

    eff = make_v2_effnet()
    (_, p_br), (_, p_whu) = infer_state_dict_5fold(eff, _fold_ckpts(V1_OUT / "checkpoints/effnet_b0_b3", "model.pt"), fb_cnn_list, device)
    _record_fb("BrEaST", "effnetb0_frozen", "EfficientNet-B0", p_br)
    _record_fb("BUSI-WHU", "effnetb0_frozen", "EfficientNet-B0", p_whu)
    del eff, fb_cnn_list
    free_mps()

    # FM FixedBox50 (materialize once, free after FMs)
    fb_pil_list = [
        materialize_batches(FixedBox50Dataset(br_sub, pil_tf, is_pil=True), batch_size=64),
        materialize_batches(FixedBox50Dataset(whu_sub, pil_tf, is_pil=True), batch_size=64),
    ]
    enc_usfm = load_usfm_encoder(USFM_CKPT, device)
    heads_usfm = load_usfm_lp_heads_v03()
    for cn, b_fb in zip(["BrEaST", "BUSI-WHU"], fb_pil_list):
        _, pat = infer_lp_from_encoder(enc_usfm, heads_usfm, b_fb, device)
        _record_fb(cn, "usfm_lp", "USFM-LP", pat)
    del enc_usfm
    free_mps()

    usfm_lo = USFMLoRAClassifier(USFM_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
    (_, p_br), (_, p_whu) = infer_lora_5fold(usfm_lo, _fold_ckpts(V1_OUT / "checkpoints/usfm_lora", "lora_state.pt"), fb_pil_list, device)
    _record_fb("BrEaST", "usfm_lora", "USFM-LoRA", p_br)
    _record_fb("BUSI-WHU", "usfm_lora", "USFM-LoRA", p_whu)
    del usfm_lo
    free_mps()

    enc_mae = load_usfmae_encoder(USFMAE_CKPT, device)
    heads_mae = load_usfmae_lp_heads_v2()
    for cn, b_fb in zip(["BrEaST", "BUSI-WHU"], fb_pil_list):
        _, pat = infer_lp_from_encoder(enc_mae, heads_mae, b_fb, device)
        _record_fb(cn, "usfmae_lp", "USF-MAE-LP", pat)
    del enc_mae
    free_mps()

    mae_lo = USFMAELoRAClassifier(USFMAE_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
    (_, p_br), (_, p_whu) = infer_lora_5fold(mae_lo, _fold_ckpts(V2_OUT / "checkpoints/usfmae_lora", "lora_state.pt"), fb_pil_list, device)
    _record_fb("BrEaST", "usfmae_lora", "USF-MAE-LoRA", p_br)
    _record_fb("BUSI-WHU", "usfmae_lora", "USF-MAE-LoRA", p_whu)
    del mae_lo, fb_pil_list
    free_mps()

    pd.DataFrame(strat_rows).to_csv(OUT_DIR / "size_stratified_bbox_fill.csv", index=False)
    pd.DataFrame(adj_rows).to_csv(OUT_DIR / "size_adjusted_bbox_fill_regression.csv", index=False)
    pd.DataFrame(fb_rows).to_csv(OUT_DIR / "fixed_box50_zero_size_leak.csv", index=False)
    pd.concat(fb_pat_frames, ignore_index=True).to_csv(OUT_DIR / "fixed_box50_6model_patient_logits.csv", index=False)
    (OUT_DIR / "part_b_glm_inputs.json").write_text(json.dumps(glm_inputs, indent=2, allow_nan=False), encoding="utf-8")

    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "size_stratified": strat_rows,
        "size_adjusted_regression": adj_rows,
        "fixed_box50": fb_rows,
    }


# ==============================================================================
# PART C: SYNTHETIC CONSOLE-UI STRESS TEST (BrEaST, BUSI-WHU, BUSI_Cairo)
# ==============================================================================
def _score_ui_pair(
    cn: str,
    mkey: str,
    mlabel: str,
    grp: str,
    f_clean: pd.DataFrame,
    p_clean: pd.DataFrame,
    f_ui: pd.DataFrame,
    p_ui: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    f_m = f_clean[["image_id", "patient_id", "label", "logit", "prob"]].merge(
        f_ui[["image_id", "logit", "prob"]], on="image_id", suffixes=("_clean", "_ui")
    )
    p_m = p_clean[["patient_id", "label", "logit", "prob"]].merge(
        p_ui[["patient_id", "logit", "prob"]], on="patient_id", suffixes=("_clean", "_ui")
    )
    assert len(f_m) == len(f_clean) and len(p_m) == len(p_clean), f"Alignment mismatch in SyntheticUI for {cn}/{mkey}"

    dl_f = np.abs(f_m["logit_ui"].to_numpy() - f_m["logit_clean"].to_numpy())
    dp_f = np.abs(f_m["prob_ui"].to_numpy() - f_m["prob_clean"].to_numpy())
    dl_p = np.abs(p_m["logit_ui"].to_numpy() - p_m["logit_clean"].to_numpy())

    y_p = p_m["label"].to_numpy(dtype=int)
    z_c = p_m["logit_clean"].to_numpy(dtype=np.float64)
    z_u = p_m["logit_ui"].to_numpy(dtype=np.float64)
    auc_c = float(roc_auc_score(y_p, z_c))
    auc_u = float(roc_auc_score(y_p, z_u))
    dl_test = delong_roc_test(y_p, z_u, z_c)

    row = {
        "cohort": cn,
        "n_frames": int(len(f_m)),
        "n_patients": int(len(p_m)),
        "auroc_clean": auc_c,
        "auroc_ui": auc_u,
        "delta_auroc": float(auc_u - auc_c),
        "p_delong": float(dl_test["p_value"]),
        "frame_mean_abs_dlogit": float(dl_f.mean()),
        "frame_median_abs_dlogit": float(np.median(dl_f)),
        "frame_max_abs_dp": float(dp_f.max()),
        "patient_mean_abs_dlogit": float(dl_p.mean()),
        "model_key": mkey,
        "model_label": mlabel,
        "group": grp,
    }
    p_out = p_m.copy()
    p_out.insert(0, "model_key", mkey)
    p_out.insert(1, "model_label", mlabel)
    p_out.insert(2, "group", grp)
    p_out.insert(3, "cohort", cn)
    print(
        f"  [SyntheticUI] {cn:10s} | {mlabel:26s} | clean={row['auroc_clean']:.3f} -> ui={row['auroc_ui']:.3f} "
        f"(Δ={row['delta_auroc']:+.4f}, p={row['p_delong']:.4f}) | mean|Δz|={row['frame_mean_abs_dlogit']:.3f}",
        flush=True,
    )
    return row, p_out


def run_synthetic_console_ui_audit(
    man_pure: pd.DataFrame,
    busi_df: pd.DataFrame,
    device: torch.device,
) -> list[dict]:
    t0 = time.time()
    df_3c = pd.concat(
        [
            man_pure[man_pure["cohort"].isin(["BrEaST", "BUSI-WHU"])][["cohort", "image_id", "patient_id", "label", "image_path", "mask_path", "bbox"]],
            busi_df[["cohort", "image_id", "patient_id", "label", "image_path", "mask_path", "bbox"]],
        ],
        ignore_index=True,
    )
    target_cohorts = ["BrEaST", "BUSI-WHU", "BUSI_Cairo"]
    sub_by_c = {cn: df_3c[df_3c["cohort"] == cn].reset_index(drop=True) for cn in target_cohorts}

    cnn_tf = build_v1_cnn_eval_tf(224)
    pil_stretch_224 = build_pil_tf(224, mode="stretch", train=False)
    pil_letter_224 = build_pil_tf(224, mode="letterbox", train=False)

    summary_rows: list[dict] = []
    pat_dfs: list[pd.DataFrame] = []

    def _build_pairs(tf, is_pil: bool) -> list[list[dict]]:
        # Order: [clean_c0, ui_c0, clean_c1, ui_c1, clean_c2, ui_c2]
        out = []
        for cn in target_cohorts:
            out.append(materialize_batches(FlexImageDataset(sub_by_c[cn], tf, mode="whole", is_pil=is_pil), batch_size=64))
            out.append(materialize_batches(FlexImageDataset(sub_by_c[cn], tf, mode="synthetic_ui", is_pil=is_pil), batch_size=64))
        return out

    def _consume_pairs(mkey: str, mlabel: str, grp: str, outs: list[tuple[pd.DataFrame, pd.DataFrame]]) -> None:
        for i, cn in enumerate(target_cohorts):
            f_c, p_c = outs[2 * i]
            f_u, p_u = outs[2 * i + 1]
            r, p_out = _score_ui_pair(cn, mkey, mlabel, grp, f_c, p_c, f_u, p_u)
            summary_rows.append(r)
            pat_dfs.append(p_out)

    # 1. CNN group (build_v1_cnn_eval_tf + is_pil=False)
    cnn_pairs = _build_pairs(cnn_tf, is_pil=False)
    r50 = make_v2_resnet50()
    _consume_pairs("resnet50_frozen", "ResNet-50", "cnn", infer_state_dict_5fold(r50, _fold_ckpts(READY_DIR / "b3_resnet50", "model.pt"), cnn_pairs, device))
    del r50
    free_mps()

    eff = make_v2_effnet()
    _consume_pairs("effnetb0_frozen", "EfficientNet-B0", "cnn", infer_state_dict_5fold(eff, _fold_ckpts(V1_OUT / "checkpoints/effnet_b0_b3", "model.pt"), cnn_pairs, device))
    del eff, cnn_pairs
    free_mps()

    # 2. PIL-stretch-224 group (7 models sharing 1 pre-rendered UI batch cache!)
    stretch_pairs = _build_pairs(pil_stretch_224, is_pil=True)

    enc_iv = load_imagenet_vit_encoder(device)
    heads_iv = joblib.load(SUPP_OUT / "p0_1_imagenet_vit/checkpoints/imagenet_vit_lp/heads_5fold.joblib")
    _consume_pairs("imagenet_vit_lp", "ImageNet-ViT-LP", "imagenet_vit", [infer_lp_from_encoder(enc_iv, heads_iv, b, device) for b in stretch_pairs])
    del enc_iv
    free_mps()

    iv_lo = ImageNetViTLoRAClassifier((8, 9, 10, 11), 8, 16, 0.05)
    _consume_pairs("imagenet_vit_lora", "ImageNet-ViT-LoRA", "imagenet_vit", infer_lora_5fold(iv_lo, _fold_ckpts(SUPP_OUT / "p0_1_imagenet_vit/checkpoints/imagenet_vit_lora", "lora_state.pt"), stretch_pairs, device))
    del iv_lo
    free_mps()

    enc_usfm = load_usfm_encoder(USFM_CKPT, device)
    heads_usfm = load_usfm_lp_heads_v03()
    _consume_pairs("usfm_lp", "USFM-LP", "ultrasound_fm", [infer_lp_from_encoder(enc_usfm, heads_usfm, b, device) for b in stretch_pairs])
    del enc_usfm
    free_mps()

    usfm_lo = USFMLoRAClassifier(USFM_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
    _consume_pairs("usfm_lora", "USFM-LoRA", "ultrasound_fm", infer_lora_5fold(usfm_lo, _fold_ckpts(V1_OUT / "checkpoints/usfm_lora", "lora_state.pt"), stretch_pairs, device))
    usfm_lo.cpu()
    free_mps()

    enc_mae = load_usfmae_encoder(USFMAE_CKPT, device)
    heads_mae = load_usfmae_lp_heads_v2()
    _consume_pairs("usfmae_lp", "USF-MAE-LP", "ultrasound_fm", [infer_lp_from_encoder(enc_mae, heads_mae, b, device) for b in stretch_pairs])
    del enc_mae
    free_mps()

    mae_lo = USFMAELoRAClassifier(USFMAE_CKPT, target_blocks=(8, 9, 10, 11), r=8, alpha=16, dropout=0.05)
    _consume_pairs("usfmae_lora", "USF-MAE-LoRA", "ultrasound_fm", infer_lora_5fold(mae_lo, _fold_ckpts(V2_OUT / "checkpoints/usfmae_lora", "lora_state.pt"), stretch_pairs, device))
    del mae_lo
    free_mps()

    p0_eff = EffNetB0Classifier()
    _consume_pairs("effnetb0_direct_stretch", "EffNetB0-DirectStretch-224", "p0_2_control", infer_state_dict_5fold(p0_eff, _fold_ckpts(SUPP_OUT / "p0_2_preprocessing_matched/checkpoints/effnetb0_direct_stretch", "model_state.pt"), stretch_pairs, device))
    del p0_eff, stretch_pairs
    free_mps()

    # 3. PIL-letterbox-224 group (USFM-LoRA-Letterbox-224 reusing usfm_lo instance)
    letter_pairs = _build_pairs(pil_letter_224, is_pil=True)
    _consume_pairs("usfm_lora_letterbox", "USFM-LoRA-Letterbox-224", "p0_2_control", infer_lora_5fold(usfm_lo, _fold_ckpts(SUPP_OUT / "p0_2_preprocessing_matched/checkpoints/usfm_lora_letterbox", "lora_state.pt"), letter_pairs, device))
    del usfm_lo, letter_pairs
    free_mps()

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "synthetic_console_ui_stress_test.csv", index=False)
    pd.concat(pat_dfs, ignore_index=True).to_csv(OUT_DIR / "synthetic_console_ui_patient_logits.csv", index=False)
    print(f"[P0-4 Part C] Completed Synthetic Console-UI stress test across 10 models x 3 cohorts in {time.time()-t0:.1f}s", flush=True)
    return summary_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="P0-4 pure-public external cohorts, size-controlled BBox, and Synthetic Console-UI stress test.")
    parser.add_argument("--prepare-only", action="store_true", help="Run CPU-only manifest preparation, BUSI reconciliation, BUS-UCLM extraction, and pHash screening only.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man_pure = load_pure_public_manifest()

    # Cohort preparation and contamination screening are immutable Stage 1 locks.
    # Reuse only after validating their schemas/counts; never spend time recomputing
    # an already-completed pHash audit before serialized inference.
    busi_path = OUT_DIR / "busi_manifest.csv"
    uclm_path = OUT_DIR / "bus_uclm_manifest.csv"
    recon_path = OUT_DIR / "busi_zip_reconciliation.json"
    phash_path = OUT_DIR / "phash_new_cohorts_audit.json"
    if all(p.is_file() for p in (busi_path, uclm_path, recon_path, phash_path)):
        busi_df = pd.read_csv(busi_path)
        uclm_df = pd.read_csv(uclm_path)
        busi_recon = json.loads(recon_path.read_text(encoding="utf-8"))
        phash_audit = json.loads(phash_path.read_text(encoding="utf-8"))
        assert len(busi_df) == 629 and busi_df["patient_id"].nunique() == 629
        assert busi_df["label"].value_counts().to_dict() == {0: 420, 1: 209}
        assert len(uclm_df) == 264 and uclm_df["patient_id"].nunique() == 41
        assert uclm_df.groupby("patient_id")["label"].nunique().max() == 1
        assert set(phash_audit["comparisons"]) == {
            f"{new}__vs__{old}"
            for new in ("BUSI_Cairo", "BUS_UCLM_2025")
            for old in ("BUS-BRA", "BrEaST", "BUSI-WHU")
        } | {"BUSI_Cairo__vs__BUS_UCLM_2025"}
        print("[P0-4] Reusing validated cohort manifests, reconciliation, and pHash locks.", flush=True)
    else:
        busi_df, busi_recon = prepare_busi_manifest()
        uclm_df = prepare_bus_uclm_manifest()
        phash_audit = run_phash_audit(busi_df, uclm_df, man_pure)

    if args.prepare_only:
        print("[P0-4] --prepare-only finished cleanly (zero MPS calls).", flush=True)
        return 0

    device = get_device()
    set_all_seeds(SEED)
    locks_v2 = json.loads((V2_OUT / "locks/busbra_oof_locks_v2.json").read_text(encoding="utf-8"))["models"]

    # Part A: 24-model evaluation on BUSI_Cairo & BUS_UCLM_2025
    r_busi, busi_uni, busi_all_pat, busi_bbox_df, busi_fb_df = eval_all_models_on_cohort(busi_df, "BUSI_Cairo", locks_v2, device)
    busi_uni.to_csv(OUT_DIR / "busi_6model_predictions.csv", index=False)
    busi_all_pat.to_csv(OUT_DIR / "busi_all_models_patient_logits.csv", index=False)
    busi_bbox_df.to_csv(OUT_DIR / "busi_bbox_fill_6model_patient_logits.csv", index=False)

    r_uclm, uclm_uni, uclm_all_pat, _, _ = eval_all_models_on_cohort(uclm_df, "BUS_UCLM_2025", locks_v2, device)
    uclm_uni.to_csv(OUT_DIR / "bus_uclm_6model_predictions.csv", index=False)
    uclm_all_pat.to_csv(OUT_DIR / "bus_uclm_all_models_patient_logits.csv", index=False)

    all_ext_rows = r_busi + r_uclm
    pd.DataFrame(all_ext_rows).to_csv(OUT_DIR / "fifth_sixth_cohort_benchmark.csv", index=False)

    # Part B: Size-controlled & Fixed-Box-50% BBox-fill audit across BrEaST, BUSI-WHU, & BUSI_Cairo
    size_audit = run_size_controlled_and_fixed_box_audit(man_pure, busi_df, busi_bbox_df, busi_fb_df, device)

    # Part C: Standardized Peripheral Synthetic Console-UI Stress Test across BrEaST, BUSI-WHU, & BUSI_Cairo
    ui_rows = run_synthetic_console_ui_audit(man_pure, busi_df, device)

    summary = {
        "busi_zip_reconciliation": busi_recon,
        "phash_new_cohorts_audit": phash_audit,
        "external_cohorts_benchmark": all_ext_rows,
        "size_controlled_bbox_audit": size_audit,
        "synthetic_console_ui_stress_test": ui_rows,
    }
    summary_txt = json.dumps(summary, indent=2, allow_nan=False)
    (OUT_DIR / "p0_4_fifth_cohort_and_size_bbox_summary.json").write_text(summary_txt, encoding="utf-8")
    (OUT_DIR / "p0_4_fifth_cohort_summary.json").write_text(summary_txt, encoding="utf-8")
    print("[P0-4] Saved complete 4th/5th cohort + size-controlled/fixed-box BBox + SyntheticUI summary.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
