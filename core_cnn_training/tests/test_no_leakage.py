"""Patient-level leakage tests for BUS-BRA official folds and WHU splits."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.splits import busbra_fold_masks  # noqa: E402

MAN = REPO / "data" / "manifests"


@pytest.fixture(scope="module")
def folds() -> pd.DataFrame:
    path = MAN / "busbra_folds.csv"
    if not path.exists():
        pytest.skip("Run scripts/01_build_manifests.py first")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def whu_split() -> pd.DataFrame:
    path = MAN / "whu_patient_split.csv"
    if not path.exists():
        pytest.skip("Run scripts/01_build_manifests.py first")
    return pd.read_csv(path)


@pytest.fixture(scope="module")
def whu_ext() -> pd.DataFrame:
    path = MAN / "whu_external.csv"
    if not path.exists():
        pytest.skip("missing whu_external.csv")
    return pd.read_csv(path)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_busbra_test_patient_disjoint(folds: pd.DataFrame, k: int) -> None:
    assert "patient_id" in folds.columns
    masks = busbra_fold_masks(folds, k, mode="official", case_col="patient_id")
    test_p = set(folds.loc[masks["test"], "patient_id"].astype(str))
    rest_p = set(folds.loc[masks["train"] | masks["valid"], "patient_id"].astype(str))
    assert test_p.isdisjoint(rest_p), f"fold{k} test patients leak into train/valid"


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_busbra_patient_safe_val_no_overlap(folds: pd.DataFrame, k: int) -> None:
    masks = busbra_fold_masks(folds, k, mode="patient_safe_val", case_col="patient_id")
    tr = set(folds.loc[masks["train"], "patient_id"].astype(str))
    va = set(folds.loc[masks["valid"], "patient_id"].astype(str))
    assert tr.isdisjoint(va)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_busbra_partition_covers_all(folds: pd.DataFrame, k: int) -> None:
    masks = busbra_fold_masks(folds, k, mode="official", case_col="patient_id")
    covered = masks["train"] | masks["valid"] | masks["test"]
    assert bool(covered.all())
    # mutually exclusive
    assert not bool((masks["train"] & masks["valid"]).any())
    assert not bool((masks["train"] & masks["test"]).any())
    assert not bool((masks["valid"] & masks["test"]).any())


def test_whu_patient_split_disjoint(whu_split: pd.DataFrame) -> None:
    sets = {
        s: set(whu_split.loc[whu_split["split"] == s, "patient_id"].astype(str))
        for s in ["train", "val", "test"]
    }
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])


def test_whu_external_patient_index_integrity(whu_ext: pd.DataFrame) -> None:
    assert "patient_id" in whu_ext.columns
    assert whu_ext["patient_id"].nunique() <= len(whu_ext)
    # multi-image patients must keep consistent label
    g = whu_ext.groupby("patient_id")["label"].nunique()
    assert int(g.max()) == 1, "Same WHU patient_index has conflicting labels"


def test_same_case_never_train_and_test(folds: pd.DataFrame) -> None:
    for k in range(1, 6):
        masks = busbra_fold_masks(folds, k, mode="official", case_col="patient_id")
        # image-level: no image_id in both
        tr_ids = set(folds.loc[masks["train"], "image_id"])
        te_ids = set(folds.loc[masks["test"], "image_id"])
        assert tr_ids.isdisjoint(te_ids)
