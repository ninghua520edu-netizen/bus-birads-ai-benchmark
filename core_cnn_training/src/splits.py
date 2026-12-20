"""Official BUS-BRA 5-fold parsing and patient-level WHU splits.

Official BUS-BRA (from MATLAB cls_partitions.m):
  - TEST  for fold k: kFold == k  (valid_k is NaN)
  - TRAIN for fold k: valid_k == 1
  - VALID for fold k: valid_k == 0

NOTE: Official train∩valid can share patients via left/right views.
Test is patient-disjoint from train+valid. We expose `patient_safe_val`
to reassign overlapping Cases entirely to train (drop from valid).
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from src.seed import SEED

SplitMode = Literal["official", "patient_safe_val"]


def busbra_fold_masks(
    folds_df: pd.DataFrame,
    fold_k: int,
    mode: SplitMode = "official",
    case_col: str | None = "Case",
) -> dict[str, pd.Series]:
    """Return boolean masks for train/valid/test for 1-indexed fold_k (1..5).

    folds_df must contain columns: ID, kFold, valid_{k}, and optionally Case.
    """
    if fold_k < 1 or fold_k > 5:
        raise ValueError(f"fold_k must be 1..5, got {fold_k}")
    col = f"valid_{fold_k}"
    if col not in folds_df.columns:
        raise KeyError(f"Missing column {col}")

    test = folds_df["kFold"].astype(int) == fold_k
    train = folds_df[col] == 1
    valid = folds_df[col] == 0

    # Sanity: every row should be exactly one of train/valid/test
    covered = train.fillna(False) | valid.fillna(False) | test
    if not bool(covered.all()):
        n_bad = int((~covered).sum())
        raise AssertionError(f"Fold {fold_k}: {n_bad} rows not in train/valid/test")

    if mode == "patient_safe_val" and case_col and case_col in folds_df.columns:
        train_cases = set(folds_df.loc[train, case_col])
        valid_cases = set(folds_df.loc[valid, case_col])
        overlap = train_cases & valid_cases
        if overlap:
            # Keep overlapping patients in TRAIN only; remove their valid rows
            drop = valid & folds_df[case_col].isin(overlap)
            valid = valid & ~drop
            # Optionally add those valid images into train (same patient already in train)
            train = train | drop

    return {"train": train, "valid": valid, "test": test}


def assert_no_patient_leakage(
    df: pd.DataFrame,
    train_mask: pd.Series,
    other_mask: pd.Series,
    patient_col: str,
    label: str = "split",
) -> list[str]:
    """Return list of error strings (empty if OK)."""
    errors: list[str] = []
    a = set(df.loc[train_mask, patient_col].astype(str))
    b = set(df.loc[other_mask, patient_col].astype(str))
    leak = a & b
    if leak:
        errors.append(f"{label}: {len(leak)} patients leak (examples: {sorted(leak)[:5]})")
    return errors


def whu_patient_split(
    patient_ids: pd.Series | np.ndarray,
    labels: pd.Series | np.ndarray,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = SEED,
) -> pd.DataFrame:
    """Stratified patient-level train/val/test split for BUSI-WHU.

    For the paper external test, use ALL WHU as test; this split is only for
    optional WHU-internal experiments.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"patient_id": patient_ids, "label": labels})
    # One label per patient (majority if multi-image — WHU is consistent)
    patients = (
        df.groupby("patient_id", as_index=False)["label"]
        .agg(lambda s: int(s.mode().iloc[0]))
    )
    parts: list[pd.DataFrame] = []
    for lab, g in patients.groupby("label"):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        # remainder test
        train_idx = idx[:n_train]
        val_idx = idx[n_train : n_train + n_val]
        test_idx = idx[n_train + n_val :]
        for subset, ii in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
            sub = g.loc[ii].copy()
            sub["split"] = subset
            parts.append(sub)
    out = pd.concat(parts, ignore_index=True)
    return out[["patient_id", "label", "split"]]
