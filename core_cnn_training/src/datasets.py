"""PyTorch Dataset wrappers with patient IDs and input-mode ablations."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    Dataset = object  # type: ignore

from src.transforms import apply_input_mode


def _load_gray_rgb(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img)


def _load_mask(path: Path | None, shape_hw: tuple[int, int]) -> np.ndarray:
    if path is None or not Path(path).exists():
        return np.zeros(shape_hw, dtype=np.uint8)
    m = Image.open(path)
    m = np.asarray(m)
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


def _parse_bbox(val: Any) -> list[int] | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    if isinstance(val, str):
        try:
            return [int(x) for x in ast.literal_eval(val)]
        except Exception:
            return None
    return None


class BusImageDataset(Dataset):
    """Generic BUS classification dataset from a manifest DataFrame.

    Required columns: image_path, label (0/1), patient_id
    Optional: mask_path, bbox, birads, split, dataset
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        transform: Callable | None = None,
        input_mode: str = "whole",
        return_meta: bool = True,
    ) -> None:
        if not HAS_TORCH:
            raise ImportError("torch is required for BusImageDataset")
        self.df = manifest.reset_index(drop=True)
        self.transform = transform
        self.input_mode = input_mode
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        image = _load_gray_rgb(Path(row["image_path"]))
        h, w = image.shape[:2]
        mask_path = row.get("mask_path", None)
        if pd.isna(mask_path) if not isinstance(mask_path, str) else False:
            mask_path = None
        mask = _load_mask(Path(mask_path) if mask_path else None, (h, w))
        bbox = _parse_bbox(row.get("bbox", None))
        image = apply_input_mode(image, mask, self.input_mode, bbox=bbox)

        if self.transform is not None:
            out = self.transform(image=image)
            tensor = out["image"]
        else:
            # fallback: HWC uint8 -> CHW float
            arr = image.astype(np.float32) / 255.0
            tensor = torch.from_numpy(arr.transpose(2, 0, 1))

        label = int(row["label"])
        item: dict[str, Any] = {
            "image": tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "patient_id": str(row["patient_id"]),
        }
        if self.return_meta:
            item["image_id"] = str(row.get("image_id", idx))
            item["birads"] = str(row.get("birads", ""))
            item["dataset"] = str(row.get("dataset", ""))
        return item


def collate_bus(batch: list[dict[str, Any]]) -> dict[str, Any]:
    images = torch.stack([b["image"] for b in batch], dim=0)
    labels = torch.stack([b["label"] for b in batch], dim=0)
    return {
        "image": images,
        "label": labels,
        "patient_id": [b["patient_id"] for b in batch],
        "image_id": [b.get("image_id", "") for b in batch],
        "birads": [b.get("birads", "") for b in batch],
        "dataset": [b.get("dataset", "") for b in batch],
    }
