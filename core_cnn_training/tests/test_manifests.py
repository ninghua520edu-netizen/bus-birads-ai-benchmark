"""Manifest schema and count smoke tests."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

MAN = Path(__file__).resolve().parents[1] / "data" / "manifests"


@pytest.fixture(scope="module")
def bus() -> pd.DataFrame:
    p = MAN / "busbra_images.csv"
    if not p.exists():
        pytest.skip("manifests missing")
    return pd.read_csv(p)


@pytest.fixture(scope="module")
def breast() -> pd.DataFrame:
    p = MAN / "breast_external.csv"
    if not p.exists():
        pytest.skip("manifests missing")
    return pd.read_csv(p)


@pytest.fixture(scope="module")
def whu() -> pd.DataFrame:
    p = MAN / "whu_external.csv"
    if not p.exists():
        pytest.skip("manifests missing")
    return pd.read_csv(p)


def test_busbra_counts(bus: pd.DataFrame) -> None:
    assert len(bus) == 1875
    assert bus["patient_id"].nunique() == 1064
    assert set(bus["label"].unique()) <= {0, 1}
    for col in ["image_path", "mask_path", "image_id", "patient_id", "birads"]:
        assert col in bus.columns
    assert (bus["image_path"].astype(str).str.len() > 0).all()


def test_breast_binary_only(breast: pd.DataFrame) -> None:
    assert len(breast) == 252  # 256 - 4 normal
    assert set(breast["label"].unique()) <= {0, 1}
    assert breast["patient_id"].nunique() == len(breast)


def test_whu_counts(whu: pd.DataFrame) -> None:
    assert len(whu) == 927
    assert whu["patient_id"].nunique() == 816


def test_leakage_report_exists() -> None:
    assert (MAN / "leakage_report.md").exists()
