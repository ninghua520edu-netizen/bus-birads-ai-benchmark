"""Path helpers. Respect BUS_DATA_ROOT; never overwrite raw data."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    env = os.environ.get("BUS_DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "data" / "raw").resolve()


def manifests_dir() -> Path:
    p = REPO_ROOT / "data" / "manifests"
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir() -> Path:
    p = REPO_ROOT / "data" / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def outputs_dir() -> Path:
    p = REPO_ROOT / "outputs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def busbra_root(root: Path | None = None) -> Path:
    root = root or data_root()
    # Support both flat and nested layouts after unzip
    candidates = [
        root / "BUSBRA",
        root / "busbra" / "BUSBRA",
        root / "BUS-BRA" / "BUSBRA",
    ]
    for c in candidates:
        if (c / "bus_data.csv").exists():
            return c
    return candidates[0]


def breast_root(root: Path | None = None) -> Path:
    root = root or data_root()
    candidates = [
        root / "BrEaST-Lesions_USG-images_and_masks",
        root / "breast" / "BrEaST-Lesions_USG-images_and_masks",
        root / "BrEaST" / "BrEaST-Lesions_USG-images_and_masks",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


def breast_xlsx(root: Path | None = None) -> Path:
    root = root or data_root()
    for c in [root / "breast.xlsx", root.parent / "breast.xlsx", root / "breast" / "breast.xlsx"]:
        # also check standard extracted dataset layout
        pass
    candidates = [
        root / "breast.xlsx",
        root.parent / "breast.xlsx",
        root / "breast" / "breast.xlsx",
    ]
    # Prefer next to images
    br = breast_root(root)
    candidates.insert(0, br.parent.parent / "breast.xlsx")
    candidates.insert(0, br.parent / "breast.xlsx")
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def whu_root(root: Path | None = None) -> Path:
    root = root or data_root()
    candidates = [
        root / "whu",
        root / "BUSI-WHU",
        root,
    ]
    for c in candidates:
        if (c / "img").is_dir():
            return c
    return candidates[0]


def whu_xlsx(root: Path | None = None) -> Path:
    root = root or data_root()
    wr = whu_root(root)
    candidates = [
        wr.parent / "whu_info.xlsx",
        root / "whu_info.xlsx",
        root / "whu" / "whu_info.xlsx",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]
