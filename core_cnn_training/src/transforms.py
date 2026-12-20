"""Image transforms for whole-image / ROI / background-only / bbox-fill / inpaint inputs."""
from __future__ import annotations

from typing import Any

import numpy as np

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    HAS_ALBU = True
except ImportError:
    HAS_ALBU = False

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Constant used by bbox_fill: ImageNet-ish mean gray in [0, 255] uint8 space.
# (0.485+0.456+0.406)/3 * 255 ≈ 114. So fill destroys shape silhouette without
# introducing a pure-black hole that still encodes lesion outline.
BBOX_FILL_VALUE_UINT8 = 114


def build_train_tf(img_size: int = 224) -> Any:
    if not HAS_ALBU:
        return None
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(img_size, img_size, border_mode=0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.2, rotate_limit=10, p=0.5, border_mode=0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_eval_tf(img_size: int = 224) -> Any:
    if not HAS_ALBU:
        return None
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(img_size, img_size, border_mode=0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def crop_roi(image: np.ndarray, mask: np.ndarray, pad: float = 0.1) -> np.ndarray:
    """Tight crop around mask foreground with relative padding."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return image
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    h, w = image.shape[:2]
    bh, bw = max(1, y1 - y0 + 1), max(1, x1 - x0 + 1)
    py, px = int(bh * pad), int(bw * pad)
    y0, y1 = max(0, y0 - py), min(h, y1 + py + 1)
    x0, x1 = max(0, x0 - px), min(w, x1 + px + 1)
    return image[y0:y1, x0:x1]


def crop_bbox(image: np.ndarray, bbox: list[int] | tuple[int, ...], pad: float = 0.1) -> np.ndarray:
    """Crop using BUS-BRA BBOX [x, y, w, h]."""
    x, y, bw, bh = [int(v) for v in bbox]
    h, w = image.shape[:2]
    py, px = int(bh * pad), int(bw * pad)
    y0, y1 = max(0, y - py), min(h, y + bh + py)
    x0, x1 = max(0, x - px), min(w, x + bw + px)
    return image[y0:y1, x0:x1]


def background_only(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero-out lesion region (shortcut / background-only ablation).

    Caveat: the hard-zero mask-shaped hole still encodes lesion silhouette
    (shape/size leak). Prefer bbox_fill or inpaint for a shape-destroyed control.
    """
    out = image.copy()
    m = mask > 0
    if out.ndim == 2:
        out[m] = 0
    else:
        out[m] = 0
    return out


def _mask_bbox_xywh(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def _resolve_bbox_xywh(
    mask: np.ndarray | None,
    bbox: list[int] | tuple[int, ...] | None,
) -> tuple[int, int, int, int] | None:
    """Prefer provided bbox [x,y,w,h]; else derive from mask foreground."""
    if bbox is not None:
        x, y, bw, bh = [int(v) for v in bbox]
        return x, y, max(1, bw), max(1, bh)
    if mask is None:
        return None
    return _mask_bbox_xywh(mask)


def bbox_fill(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    bbox: list[int] | tuple[int, ...] | None = None,
    fill_value: int = BBOX_FILL_VALUE_UINT8,
) -> np.ndarray:
    """Fill the lesion **bounding box** with a constant gray.

    Unlike ``background_only`` (mask-shaped zero hole → silhouette leak), this
    paints a rectangular region so lesion outline/shape is destroyed.

    Fill value default: ``BBOX_FILL_VALUE_UINT8=114`` ≈ ImageNet mean gray in
    uint8 [0,255] (not pure black). Documented choice — do not silently switch
    to 0 without updating papers/runbook.

    Bbox source: ``bbox`` if given ([x,y,w,h]); else axis-aligned box of ``mask``.
    """
    box = _resolve_bbox_xywh(mask, bbox)
    if box is None:
        return image.copy()
    x, y, bw, bh = box
    out = image.copy()
    h, w = out.shape[:2]
    y0, y1 = max(0, y), min(h, y + bh)
    x0, x1 = max(0, x), min(w, x + bw)
    if y0 >= y1 or x0 >= x1:
        return out
    fv = int(fill_value)
    if out.ndim == 2:
        out[y0:y1, x0:x1] = fv
    else:
        out[y0:y1, x0:x1] = fv
    return out


def inpaint_lesion(
    image: np.ndarray,
    mask: np.ndarray,
    dilate_px: int = 2,
) -> np.ndarray:
    """Fill lesion **mask** region so silhouette is not a hard zero hole.

    Prefer OpenCV ``cv2.INPAINT_TELEA`` when available (opencv-python-headless
    is in requirements). Fallback (no cv2): mean-fill of a slightly dilated
    mask region — named clearly as mean-fill fallback, not true inpainting.
    """
    if mask is None:
        raise ValueError("inpaint requires mask")
    out = image.copy()
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return out

    # Ensure 3-channel uint8 for cv2.inpaint; restore shape at end.
    was_gray = out.ndim == 2
    if was_gray:
        img_u8 = out.astype(np.uint8) if out.dtype != np.uint8 else out
        img_bgr = np.stack([img_u8, img_u8, img_u8], axis=-1)
    else:
        img_bgr = out.astype(np.uint8) if out.dtype != np.uint8 else out.copy()

    if HAS_CV2:
        kernel = np.ones((3, 3), np.uint8)
        if dilate_px > 0:
            m_d = cv2.dilate(m, kernel, iterations=int(dilate_px))
        else:
            m_d = m
        # TELEA inpaint; radius 3 is a light default for ultrasound lesions.
        repaired = cv2.inpaint(img_bgr, m_d, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        if was_gray:
            return repaired[:, :, 0]
        return repaired

    # Fallback without cv2: mean-fill of slightly dilated mask (numpy only).
    # This is NOT Telea inpainting — documented fallback for CI / minimal envs.
    m_d = m
    if dilate_px > 0:
        # Cheap box dilate via max-pooling-like shifts
        from numpy.lib.stride_tricks import sliding_window_view  # local import

        pad = int(dilate_px)
        padded = np.pad(m, pad, mode="constant")
        # OR over (2*pad+1)^2 neighborhood
        win = sliding_window_view(padded, (2 * pad + 1, 2 * pad + 1))
        m_d = (win.max(axis=(-1, -2)) > 0).astype(np.uint8)
    fg = m_d > 0
    bg = ~fg
    if was_gray:
        if bg.any():
            mean_v = float(out[bg].mean())
        else:
            mean_v = float(out.mean())
        out[fg] = mean_v
        return out
    for c in range(out.shape[2]):
        ch = out[:, :, c]
        if bg.any():
            mean_v = float(ch[bg].mean())
        else:
            mean_v = float(ch.mean())
        out[:, :, c][fg] = mean_v
    return out


def apply_input_mode(
    image: np.ndarray,
    mask: np.ndarray | None,
    mode: str,
    bbox: list[int] | None = None,
) -> np.ndarray:
    mode = mode.lower().replace("-", "_")
    if mode in ("whole", "full", "image"):
        return image
    if mode in ("gt_roi", "mask_roi"):
        if mask is None:
            raise ValueError("gt_roi requires mask")
        return crop_roi(image, mask)
    if mode in ("bbox_roi", "auto_roi"):
        if bbox is not None:
            return crop_bbox(image, bbox)
        if mask is None:
            raise ValueError("bbox_roi/auto_roi needs bbox or mask")
        return crop_roi(image, mask)
    if mode in ("background", "background_only", "bg"):
        if mask is None:
            raise ValueError("background_only requires mask")
        return background_only(image, mask)
    if mode in ("bbox_fill", "box_fill"):
        # aliases: bbox-fill (handled by replace), box_fill
        if mask is None and bbox is None:
            raise ValueError("bbox_fill requires bbox or mask")
        return bbox_fill(image, mask=mask, bbox=bbox)
    if mode in ("inpaint", "inpainted"):
        if mask is None:
            raise ValueError("inpaint requires mask")
        return inpaint_lesion(image, mask)
    raise ValueError(f"Unknown input mode: {mode}")
