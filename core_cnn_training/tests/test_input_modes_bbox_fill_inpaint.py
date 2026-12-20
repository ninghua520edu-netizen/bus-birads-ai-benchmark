"""Unit tests: bbox_fill / inpaint destroy hard-zero silhouette unlike background."""
from __future__ import annotations

import numpy as np
import pytest

from src.transforms import (
    BBOX_FILL_VALUE_UINT8,
    apply_input_mode,
    background_only,
    bbox_fill,
    inpaint_lesion,
)


def _synthetic() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260528)
    img = rng.integers(30, 220, size=(80, 80), dtype=np.uint8)
    mask = np.zeros((80, 80), dtype=np.uint8)
    # Irregular-ish blob (not a perfect rectangle) so silhouette ≠ bbox
    mask[25:55, 30:58] = 1
    mask[28:32, 25:30] = 1
    return img, mask


def test_background_is_hard_zero_silhouette() -> None:
    img, mask = _synthetic()
    bg = background_only(img, mask)
    assert (bg[mask > 0] == 0).all()
    # Outside mask unchanged
    assert np.array_equal(bg[mask == 0], img[mask == 0])


def test_bbox_fill_not_all_zeros_and_differs_from_background() -> None:
    img, mask = _synthetic()
    bg = apply_input_mode(img, mask, "background")
    bf = apply_input_mode(img, mask, "bbox_fill")
    bf_alias = apply_input_mode(img, mask, "bbox-fill")
    bf_box = apply_input_mode(img, mask, "box_fill")

    assert np.array_equal(bf, bf_alias)
    assert np.array_equal(bf, bf_box)

    # Filled bbox region is constant gray, not hard zeros
    ys, xs = np.where(mask > 0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    region = bf[y0:y1, x0:x1]
    assert (region == BBOX_FILL_VALUE_UINT8).all()
    assert not (region == 0).all()

    # Differs from background: background has mask-shaped zeros; bbox_fill has rectangle
    assert not np.array_equal(bf, bg)
    # Pixels inside mask: background all 0; bbox_fill all fill_value
    assert (bg[mask > 0] == 0).all()
    assert (bf[mask > 0] == BBOX_FILL_VALUE_UINT8).all()


def test_bbox_fill_uses_explicit_bbox() -> None:
    img, mask = _synthetic()
    # Explicit bbox larger than mask blob
    bbox = [10, 10, 50, 50]
    bf = bbox_fill(img, mask=mask, bbox=bbox)
    assert (bf[10:60, 10:60] == BBOX_FILL_VALUE_UINT8).all()


def test_inpaint_not_hard_zero_silhouette() -> None:
    img, mask = _synthetic()
    bg = apply_input_mode(img, mask, "background")
    ip = apply_input_mode(img, mask, "inpaint")
    ip2 = apply_input_mode(img, mask, "inpainted")
    assert np.array_equal(ip, ip2)

    # Inpainted (or mean-fill fallback) lesion pixels are not all zeros
    lesion_vals = ip[mask > 0].astype(np.float64)
    assert not (lesion_vals == 0).all()
    # Should have some variance or at least differ from pure black hole
    assert lesion_vals.mean() > 1.0 or lesion_vals.var() > 0.0
    assert not np.array_equal(ip, bg)

    # Direct API same behavior
    ip_direct = inpaint_lesion(img, mask)
    assert ip_direct.shape == img.shape
    assert not (ip_direct[mask > 0] == 0).all()


def test_unknown_mode_raises() -> None:
    img, mask = _synthetic()
    with pytest.raises(ValueError, match="Unknown input mode"):
        apply_input_mode(img, mask, "not_a_real_mode")
