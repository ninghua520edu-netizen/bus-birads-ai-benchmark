"""Shared utilities for Paper 1 v2.0 Isolated Pure-Public P0 + P2 Supplemental Experiments.
Strictly read-only on all v2.0 and historical outputs; all artifacts stay inside
`analysis/experiments/paper1_v2_p0_p2_supplements/`.
Zero- policy: cohort is completely excluded from all manifests,
training, inference, probing, and statistical evaluations.
"""
from __future__ import annotations

import ast
import hashlib
import io
import sys
import warnings
import zipfile
import random
from pathlib import Path
from typing import Callable, Iterable

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import joblib
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from scipy.special import expit, logit as sp_logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tvm
from torchvision import transforms

PROJECT = Path(os.environ.get("BUS_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
SUPP_ROOT = PROJECT / "analysis/experiments/paper1_v2_p0_p2_supplements"
SUPP_OUT = SUPP_ROOT / "outputs"
V2_ROOT = PROJECT / "analysis/experiments/paper1_v2_realbus"
V2_OUT = V2_ROOT / "outputs"
V1_ROOT = PROJECT / "analysis/experiments/paper1_v1_natcomm"
V1_OUT = V1_ROOT / "outputs"
V07_DIR = PROJECT / "analysis/experiments/unified_4cohort_b3_v3"
READY_DIR = PROJECT / "results/models/ready"
USFM_CKPT = READY_DIR / "foundation/USFM/USFM_latest.pth"
USFMAE_CKPT = READY_DIR / "foundation/USF-MAE/USF-MAE_full_pretrain_43dataset_100epochs.pt"
USFM_V03_ZIP = PROJECT / "analysis/experiments/usfm_v03/paper1_usfm_delivery_v03_20261108.zip"

SEED = 20260528
B_BOOT = 2000
EPS = 1e-6
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NEUTRAL_GRAY_UINT8 = 114

sys.path.insert(0, str(V2_ROOT))
import common.v1_bridge  # noqa: E402, F401
from common.usfmae_backbone import LoRALinear, USFMAELoRAClassifier, load_usfmae_encoder  # noqa: E402
from v1_common.stats_utils import auc_ci, make_boot_sets, paired_auc  # noqa: E402
from v1_common.usfm_backbone import USFMLoRAClassifier, load_usfm_encoder  # noqa: E402

sys.path.insert(0, str(PROJECT / "analysis/code_release_v1"))
from src.metrics import delong_roc_test  # noqa: E402
from src.transforms import apply_input_mode, build_eval_tf as build_v1_cnn_eval_tf  # noqa: E402


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pure_public_manifest() -> pd.DataFrame:
    """Load master_image_manifest.csv strictly filtered to pure-public cohorts (cohort != '')."""
    df = pd.read_csv(V1_OUT / "predictions/master_image_manifest.csv")
    df = df[df["cohort"].astype(str).isin(["BUS-BRA", "BrEaST", "BUSI-WHU", "BUSI_Cairo", "BUS_UCLM"])].reset_index(drop=True)
    assert not (df["cohort"].astype(str) == "").any(), "Zero- invariant violated!"
    return df


# ==============================================================================
# IMAGENET ViT-B/16 EXACT TIMM WRAPPER (IDENTICAL LoRA TO USFM & USF-MAE)
# ==============================================================================
def load_imagenet_vit_encoder(device: torch.device | str = "cpu") -> nn.Module:
    tv = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
    tv_sd = tv.state_dict()
    tm = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, global_pool="token")
    mapped = {
        "cls_token": tv_sd["class_token"],
        "pos_embed": tv_sd["encoder.pos_embedding"],
        "patch_embed.proj.weight": tv_sd["conv_proj.weight"],
        "patch_embed.proj.bias": tv_sd["conv_proj.bias"],
        "norm.weight": tv_sd["encoder.ln.weight"],
        "norm.bias": tv_sd["encoder.ln.bias"],
    }
    for i in range(12):
        p = f"encoder.layers.encoder_layer_{i}"
        q = f"blocks.{i}"
        mapped[f"{q}.norm1.weight"] = tv_sd[f"{p}.ln_1.weight"]
        mapped[f"{q}.norm1.bias"] = tv_sd[f"{p}.ln_1.bias"]
        mapped[f"{q}.attn.qkv.weight"] = tv_sd[f"{p}.self_attention.in_proj_weight"]
        mapped[f"{q}.attn.qkv.bias"] = tv_sd[f"{p}.self_attention.in_proj_bias"]
        mapped[f"{q}.attn.proj.weight"] = tv_sd[f"{p}.self_attention.out_proj.weight"]
        mapped[f"{q}.attn.proj.bias"] = tv_sd[f"{p}.self_attention.out_proj.bias"]
        mapped[f"{q}.norm2.weight"] = tv_sd[f"{p}.ln_2.weight"]
        mapped[f"{q}.norm2.bias"] = tv_sd[f"{p}.ln_2.bias"]
        mapped[f"{q}.mlp.fc1.weight"] = tv_sd[f"{p}.mlp.0.weight"]
        mapped[f"{q}.mlp.fc1.bias"] = tv_sd[f"{p}.mlp.0.bias"]
        mapped[f"{q}.mlp.fc2.weight"] = tv_sd[f"{p}.mlp.3.weight"]
        mapped[f"{q}.mlp.fc2.bias"] = tv_sd[f"{p}.mlp.3.bias"]
    tm.load_state_dict(mapped, strict=True)
    tm.to(device)
    tm.eval()
    return tm


class ImageNetViTLoRAClassifier(nn.Module):
    """ImageNet-1K ViT-B/16 with identical LoRA injection on blocks 8..11."""

    def __init__(
        self,
        target_blocks: Iterable[int] = (8, 9, 10, 11),
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.backbone = load_imagenet_vit_encoder(device="cpu")
        for p in self.backbone.parameters():
            p.requires_grad = False
        for bidx in target_blocks:
            blk = self.backbone.blocks[bidx]
            blk.attn.qkv = LoRALinear(blk.attn.qkv, r=r, alpha=alpha, dropout=dropout)
            blk.attn.proj = LoRALinear(blk.attn.proj, r=r, alpha=alpha, dropout=dropout)
        self.head = nn.Linear(768, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(1)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        cur = dict(self.named_parameters())
        for k, v in sd.items():
            cur[k].data.copy_(v.to(cur[k].device))


class EffNetB0Classifier(nn.Module):
    """EfficientNet-B0 wrapper exposing both penultimate 1280-D features and scalar logit."""

    def __init__(self) -> None:
        super().__init__()
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = m.features
        self.avgpool = m.avgpool
        self.dropout = m.classifier[0]
        self.fc = nn.Linear(m.classifier[1].in_features, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.avgpool(self.features(x))
        return torch.flatten(f, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.forward_features(x)
        return self.fc(self.dropout(f)).squeeze(1)


# ==============================================================================
# LOCKED UPSTREAM LINEAR-PROBE HEADS LOADING
# ==============================================================================
def load_usfm_lp_heads_v03() -> dict[int, dict]:
    """Load exact locked U1_fold{k}.joblib heads from USFM v0.3 delivery zip."""
    with zipfile.ZipFile(USFM_V03_ZIP) as zf:
        inner = zf.read("paper1_usfm_delivery_v03_20261108/paper1_usfm_main_v03_20261108.zip")
    with zipfile.ZipFile(io.BytesIO(inner)) as izf:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return {
                k: joblib.load(io.BytesIO(izf.read(f"paper1_usfm_main_v03_20261108/heads/U1_fold{k}.joblib")))
                for k in range(1, 6)
            }


def load_usfmae_lp_heads_v2() -> dict[int, dict]:
    """Load exact locked USF-MAE-LP fold{k}.joblib heads from v2.0 outputs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            k: joblib.load(V2_OUT / f"checkpoints/usfmae_lp/fold{k}.joblib")
            for k in range(1, 6)
        }


def _unpack_lp_head(head_obj: object) -> tuple[object, object]:
    if isinstance(head_obj, dict):
        return head_obj["scaler"], head_obj["model"]
    if isinstance(head_obj, (tuple, list)) and len(head_obj) == 2:
        return head_obj[0], head_obj[1]
    raise TypeError(f"Unsupported LP head format: {type(head_obj)}")


# ==============================================================================
# PREPROCESSING, COUNTERFACTUALS & SYNTHETIC CONSOLE UI OVERLAY
# ==============================================================================
class LetterboxPIL:
    """Aspect-preserving letterbox resize with black (0) padding matching code_release_v1."""

    def __init__(self, img_size: int = 224) -> None:
        self.img_size = img_size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.img_size / float(max(w, h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (self.img_size, self.img_size), (0, 0, 0))
        canvas.paste(resized, ((self.img_size - nw) // 2, (self.img_size - nh) // 2))
        return canvas


def build_pil_tf(img_size: int = 224, mode: str = "stretch", train: bool = False) -> transforms.Compose:
    resize_op = (
        LetterboxPIL(img_size)
        if mode == "letterbox"
        else transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC)
    )
    ops = [resize_op]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(ops)


def parse_bbox(s: object) -> list[int] | None:
    if not isinstance(s, str) or not s.strip() or s.strip().lower() == "nan":
        return None
    val = ast.literal_eval(s)
    return [int(v) for v in val]


def crop_bbox_with_margin(
    img_arr: np.ndarray,
    mask_arr: np.ndarray | None,
    bbox: list[int] | None,
    margin_frac: float = 0.20,
) -> np.ndarray:
    """Crop lesion bounding box [x, y, w, h] (or mask-derived box) with relative margin."""
    h, w = img_arr.shape[:2]
    if bbox is not None and len(bbox) == 4:
        x, y, bw_in, bh_in = [int(v) for v in bbox]
        x0, y0, x1, y1 = x, y, x + max(1, bw_in), y + max(1, bh_in)
    elif mask_arr is not None:
        m = mask_arr[..., 0] if mask_arr.ndim == 3 else mask_arr
        ys, xs = np.where(m > 0)
        if len(xs) == 0:
            return img_arr
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
    else:
        return img_arr
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    mx, my = int(round(bw * margin_frac)), int(round(bh * margin_frac))
    cx0, cx1 = max(0, x0 - mx), min(w, x1 + mx)
    cy0, cy1 = max(0, y0 - my), min(h, y1 + my)
    assert cx1 > cx0 and cy1 > cy0, f"Invalid cropped bbox {(cx0, cy0, cx1, cy1)} for shape {(h, w)}"
    return img_arr[cy0:cy1, cx0:cx1]


def _apply_synthetic_console_ui_impl(
    img_arr: np.ndarray,
    mask_arr: np.ndarray | None = None,
    bbox: list[int] | None = None,
) -> tuple[np.ndarray, float]:
    """Zero-scaling, same-canvas peripheral synthetic ultrasound console UI overlay.

    Draws deterministic top header bar, left grayscale/Doppler colorbar, right depth
    centimeter ruler, bottom footer bar with calipers, and 1px peripheral white border
    on the exact original (H, W) canvas. Applies zero-lesion-occlusion guard if
    mask_arr or bbox [x, y, w, h] is provided, returning (output_rgb, clipped_ui_fraction).
    """
    orig = np.asarray(img_arr, dtype=np.uint8)
    if orig.ndim == 2:
        orig = np.stack([orig, orig, orig], axis=-1)
    elif orig.shape[2] > 3:
        orig = orig[..., :3]
    h, w = orig.shape[:2]

    top_h = min(max(1, h // 3), max(14, int(round(0.06 * h))))
    bot_h = min(max(1, h // 3), max(12, int(round(0.05 * h))))
    side_w = min(max(1, w // 3), max(10, int(round(0.04 * w))))

    canvas = Image.fromarray(orig.copy())
    ui_mask_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)
    mdraw = ImageDraw.Draw(ui_mask_img)
    font = ImageFont.load_default()

    # 1. Top header bar (black bar + crisp white/cyan synthetic scanner text)
    draw.rectangle([0, 0, w - 1, top_h - 1], fill=(0, 0, 0))
    mdraw.rectangle([0, 0, w - 1, top_h - 1], fill=255)
    hdr_txt = "MI 1.2  TIS 0.4  14L5  60Hz  DEPTH 4.0cm"
    tx = min(max(2, side_w), max(2, w - 4))
    ty = max(0, (top_h - 10) // 2)
    draw.text((tx, ty), hdr_txt, fill=(170, 240, 255), font=font)

    # 2. Bottom footer bar (black bar + gain/DR text + caliper markers)
    fy0 = max(top_h, h - bot_h)
    draw.rectangle([0, fy0, w - 1, h - 1], fill=(0, 0, 0))
    mdraw.rectangle([0, fy0, w - 1, h - 1], fill=255)
    ftr_txt = "GAIN 58  DR 65dB  GN -2  FR 32"
    fty = min(h - 1, fy0 + max(0, (h - fy0 - 10) // 2))
    draw.text((tx, fty), ftr_txt, fill=(235, 245, 255), font=font)
    # Caliper icon markers (+ and x) on bottom-right of footer
    cx1 = max(tx + 4, w - side_w - 16)
    cx2 = max(tx + 8, w - side_w - 6)
    cy = min(h - 2, max(fy0 + 1, fy0 + (h - fy0) // 2))
    draw.line([(cx1 - 3, cy), (cx1 + 3, cy)], fill=(255, 230, 80), width=1)
    draw.line([(cx1, cy - 3), (cx1, cy + 3)], fill=(255, 230, 80), width=1)
    draw.line([(cx2 - 3, cy - 3), (cx2 + 3, cy + 3)], fill=(120, 245, 255), width=1)
    draw.line([(cx2 - 3, cy + 3), (cx2 + 3, cy - 3)], fill=(120, 245, 255), width=1)

    # 3. Left vertical grayscale/Doppler reference colorbar (4% width, 20%..80% height)
    cb_y0 = max(top_h, int(round(0.20 * h)))
    cb_y1 = min(fy0, int(round(0.80 * h)))
    if cb_y1 > cb_y0 + 4 and side_w >= 4:
        draw.rectangle([0, cb_y0, side_w - 1, cb_y1 - 1], fill=(0, 0, 0))
        mdraw.rectangle([0, cb_y0, side_w - 1, cb_y1 - 1], fill=255)
        cb_h = cb_y1 - cb_y0
        dop_h = max(2, int(round(0.25 * cb_h)))
        bar_x0 = 1
        bar_x1 = max(bar_x0 + 1, side_w - 4)
        for yy in range(cb_y0 + 1, cb_y1 - 1):
            rel = (yy - cb_y0) / float(max(1, cb_h - 1))
            if yy - cb_y0 < dop_h:
                t = (yy - cb_y0) / float(max(1, dop_h - 1))
                if t < 0.5:
                    u = t * 2.0
                    col = (255, int(round(220 * u)), int(round(40 * (1.0 - u))))
                else:
                    u = (t - 0.5) * 2.0
                    col = (int(round(80 * (1.0 - u))), int(round(220 * (1.0 - u * 0.5))), 255)
            else:
                g = int(round(255.0 * max(0.0, min(1.0, 1.0 - (rel - 0.25) / 0.75))))
                col = (g, g, g)
            draw.line([(bar_x0, yy), (bar_x1, yy)], fill=col, width=1)
        for frac in (0.0, 0.25, 0.50, 0.75, 1.0):
            ty_tick = min(cb_y1 - 1, max(cb_y0, cb_y0 + int(round(frac * (cb_h - 1)))))
            draw.line([(bar_x1 + 1, ty_tick), (side_w - 1, ty_tick)], fill=(255, 255, 255), width=1)

    # 4. Right vertical depth centimeter ruler (4% width, tick marks every 8% height + "cm" labels)
    rx0 = max(side_w, w - side_w)
    if fy0 > top_h + 4 and w - rx0 >= 4:
        draw.rectangle([rx0, top_h, w - 1, fy0 - 1], fill=(0, 0, 0))
        mdraw.rectangle([rx0, top_h, w - 1, fy0 - 1], fill=255)
        draw.line([(rx0 + 1, top_h), (rx0 + 1, fy0 - 1)], fill=(210, 225, 235), width=1)
        step = max(4, int(round(0.08 * h)))
        tick_idx = 0
        for yy in range(top_h + step // 2, fy0 - 2, step):
            tick_len = max(3, (w - rx0) // 2) if (tick_idx % 2 == 0) else max(2, (w - rx0) // 3)
            draw.line([(rx0 + 1, yy), (min(w - 1, rx0 + 1 + tick_len), yy)], fill=(255, 255, 255), width=1)
            if tick_idx % 2 == 0 and yy + 8 < fy0:
                cm_val = tick_idx // 2 + 1
                lbl = f"{cm_val}cm" if (w - rx0) >= 24 else f"{cm_val}"
                draw.text((min(w - 1, rx0 + 2), yy + 1), lbl, fill=(180, 235, 255), font=font)
            tick_idx += 1

    # 5. 1px peripheral white frame border
    draw.rectangle([0, 0, w - 1, h - 1], outline=(255, 255, 255), width=1)
    mdraw.rectangle([0, 0, w - 1, h - 1], outline=255, width=1)

    ui_arr = np.asarray(canvas, dtype=np.uint8)
    ui_written = np.asarray(ui_mask_img, dtype=np.uint8) > 0

    # Zero-lesion-occlusion guard
    lesion_guard = np.zeros((h, w), dtype=bool)
    if mask_arr is not None:
        m2 = mask_arr[..., 0] if mask_arr.ndim == 3 else mask_arr
        if (m2 > 0).any():
            lesion_guard |= (m2 > 0)
    if not lesion_guard.any() and bbox is not None and len(bbox) == 4:
        bx, by, bw_b, bh_b = [int(v) for v in bbox]
        bx0, bx1 = max(0, bx), min(w, bx + max(1, bw_b))
        by0, by1 = max(0, by), min(h, by + max(1, bh_b))
        if bx1 > bx0 and by1 > by0:
            lesion_guard[by0:by1, bx0:bx1] = True

    clipped = ui_written & lesion_guard
    clip_frac = float(clipped.sum() / max(1, int(ui_written.sum())))
    if lesion_guard.any():
        ui_arr = ui_arr.copy()
        ui_arr[lesion_guard] = orig[lesion_guard]
    return ui_arr, clip_frac


def apply_synthetic_console_ui(
    img_arr: np.ndarray,
    mask_arr: np.ndarray | None = None,
    bbox: list[int] | None = None,
) -> np.ndarray:
    """Zero-scaling, same-canvas peripheral synthetic ultrasound console UI overlay."""
    out, _ = _apply_synthetic_console_ui_impl(img_arr, mask_arr=mask_arr, bbox=bbox)
    return out


def make_cf_rgb(img_path: str, mask_path: object, bbox_str: object, mode: str) -> np.ndarray:
    img = np.asarray(Image.open(img_path).convert("RGB"))
    if mode == "whole":
        return img
    msk = (
        np.asarray(Image.open(str(mask_path)))
        if (mask_path is not None and str(mask_path).strip() not in ("", "nan", "None") and Path(str(mask_path)).is_file())
        else None
    )
    bbox = parse_bbox(bbox_str)
    if mode == "synthetic_ui":
        return apply_synthetic_console_ui(img, mask_arr=msk, bbox=bbox)
    if mode == "roi_margin20":
        return crop_bbox_with_margin(img, msk, bbox, margin_frac=0.20)
    if mode == "roi_tight":
        return crop_bbox_with_margin(img, msk, bbox, margin_frac=0.0)
    assert msk is not None, f"Missing mask for counterfactual mode {mode}: {img_path}"
    m2 = msk[..., 0] if msk.ndim == 3 else msk
    if mode == "shape":
        fg = (m2 > 0).astype(np.uint8) * 255
        return np.stack([fg, fg, fg], axis=-1)
    if mode == "shape_inv":
        bg = (m2 == 0).astype(np.uint8) * 255
        return np.stack([bg, bg, bg], axis=-1)
    return apply_input_mode(img, m2, mode=mode, bbox=bbox)


def make_fixed_box_erased_rgb(img_path: str, mask_path: str, box_frac: float = 0.50) -> np.ndarray:
    """Zero-size-leakage counterfactual: erases an IDENTICAL fixed fraction (box_frac x box_frac)
    centered on lesion centroid with neutral gray (114), so box area carries ZERO lesion-size info!
    """
    img = np.asarray(Image.open(img_path).convert("RGB")).copy()
    h, w = img.shape[:2]
    msk = np.asarray(Image.open(mask_path))
    m2 = msk[..., 0] if msk.ndim == 3 else msk
    ys, xs = np.where(m2 > 0)
    cy = int(round(ys.mean())) if len(ys) > 0 else h // 2
    cx = int(round(xs.mean())) if len(xs) > 0 else w // 2
    bh = max(2, int(round(h * box_frac)))
    bw = max(2, int(round(w * box_frac)))
    y0 = max(0, min(h - bh, cy - bh // 2))
    x0 = max(0, min(w - bw, cx - bw // 2))
    img[y0 : y0 + bh, x0 : x0 + bw] = NEUTRAL_GRAY_UINT8
    return img


# ==============================================================================
# DATASETS, INFERENCE & STATISTICAL EVALUATION HELPERS
# ==============================================================================
class FlexImageDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tf,
        mode: str = "whole",
        path_col: str = "image_path",
        pil_cache: dict[str, Image.Image] | None = None,
        is_pil: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tf = tf
        self.mode = mode
        self.path_col = path_col
        self.pil_cache = pil_cache
        self.is_pil = is_pil

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        r = self.df.iloc[idx]
        p = str(r[self.path_col])
        arr: np.ndarray | None = None
        if self.mode == "whole" and self.pil_cache is not None and p in self.pil_cache:
            pil = self.pil_cache[p]
        elif self.mode == "whole":
            pil = Image.open(p).convert("RGB")
        else:
            arr = make_cf_rgb(p, r.get("mask_path", None), r.get("bbox", None), self.mode)
            pil = Image.fromarray(arr)
        if self.is_pil:
            img_out = self.tf(pil)
        else:
            np_img = arr if arr is not None else np.asarray(pil)
            img_out = self.tf(image=np_img)["image"]
        return {
            "image": img_out,
            "label": int(r["label"]),
            "image_id": str(r["image_id"]),
            "patient_id": str(r["patient_id"]),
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


def infer_model_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            x = batch["image"].to(device)
            lg = model(x).detach().cpu().numpy().reshape(-1)
            pr = 1.0 / (1.0 + np.exp(-np.clip(lg, -40.0, 40.0)))
            for iid, pid, lab, l, p in zip(batch["image_id"], batch["patient_id"], batch["label"].numpy(), lg, pr):
                rows.append({"image_id": str(iid), "patient_id": str(pid), "label": int(lab), "logit": float(l), "prob": float(p)})
    return pd.DataFrame(rows)


def infer_ensemble_logits(models: list[nn.Module], loader: DataLoader, device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_fold = [infer_model_logits(m, loader, device).rename(columns={"logit": f"logit_fold{i}"}) for i, m in enumerate(models, 1)]
    merged = per_fold[0][["image_id", "patient_id", "label"]].copy()
    for i, df_f in enumerate(per_fold, 1):
        merged[f"logit_fold{i}"] = df_f[f"logit_fold{i}"].to_numpy()
    fcols = [f"logit_fold{i}" for i in range(1, len(models) + 1)]
    merged["logit"] = merged[fcols].mean(axis=1)
    merged["prob"] = 1.0 / (1.0 + np.exp(-np.clip(merged["logit"].to_numpy(), -40.0, 40.0)))
    pat = patient_mean_logit(merged)
    return merged, pat


def infer_lp_from_encoder(
    enc: nn.Module,
    heads: dict,
    loader: DataLoader,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Infer 5-fold linear probe logits supporting both (scaler, model) tuples and {'scaler', 'model'} dicts."""
    enc.eval()
    f_chunks, iids, pids, labs = [], [], [], []
    with torch.no_grad():
        for b in loader:
            f = enc(b["image"].to(device))
            if f.ndim > 2:
                f = torch.flatten(f, 1)
            f_chunks.append(f.detach().cpu().numpy().astype(np.float64))
            iids.extend(b["image_id"])
            pids.extend(b["patient_id"])
            labs.extend(b["label"].numpy().tolist())
    x_f = np.concatenate(f_chunks, axis=0)
    fold_logits = []
    for k in sorted(heads.keys()):
        sc, clf = _unpack_lp_head(heads[k])
        fold_logits.append(clf.decision_function(sc.transform(x_f)))
    z_f = np.mean(fold_logits, axis=0)
    df_i = pd.DataFrame({
        "image_id": [str(a) for a in iids],
        "patient_id": [str(a) for a in pids],
        "label": labs,
        "logit": z_f,
    })
    df_i["prob"] = 1.0 / (1.0 + np.exp(-np.clip(z_f, -40.0, 40.0)))
    return df_i, patient_mean_logit(df_i)


def extract_penultimate_patient_feats(
    models_or_enc: list[nn.Module] | nn.Module,
    df: pd.DataFrame,
    tf,
    device: torch.device,
    mode: str = "whole",
    oof_fold_map: dict[str, int] | None = None,
    is_pil: bool = True,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Extract patient-mean penultimate embeddings (strictly OOS for BUS-BRA if oof_fold_map provided)."""
    assert not (df["cohort"].astype(str) == "").any(), "Zero- invariant violated!"
    ds = FlexImageDataset(df, tf, mode=mode, is_pil=is_pil)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    def run_one(m: nn.Module) -> np.ndarray:
        m.eval()
        chunks = []
        with torch.no_grad():
            for b in loader:
                x = b["image"].to(device)
                if hasattr(m, "forward_features"):
                    f = m.forward_features(x)
                elif hasattr(m, "backbone"):
                    f = m.backbone(x)
                else:
                    f = m(x)
                if f.ndim > 2:
                    f = torch.flatten(f, 1)
                assert f.ndim == 2 and f.shape[1] > 1, f"Expected 2D penultimate features, got shape {tuple(f.shape)}"
                chunks.append(f.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)

    if isinstance(models_or_enc, list):
        all_f = [run_one(m) for m in models_or_enc]
        if oof_fold_map is not None:
            out = np.zeros_like(all_f[0])
            for idx, r in df.reset_index(drop=True).iterrows():
                pid = str(r["patient_id"])
                if str(r["cohort"]) == "BUS-BRA" and pid in oof_fold_map:
                    fk = oof_fold_map[pid] - 1
                    out[idx] = all_f[fk][idx]
                else:
                    out[idx] = np.mean([af[idx] for af in all_f], axis=0)
            img_feats = out
        else:
            img_feats = np.mean(all_f, axis=0)
    else:
        img_feats = run_one(models_or_enc)

    meta = df[["cohort", "patient_id", "label"]].copy().reset_index(drop=True)
    meta["ukey"] = meta["cohort"].astype(str) + "::" + meta["patient_id"].astype(str)
    pat_rows = []
    pat_feats = []
    for ukey, grp in meta.groupby("ukey", sort=True):
        idxs = grp.index.to_numpy()
        pat_feats.append(img_feats[idxs].mean(axis=0))
        pat_rows.append({"ukey": ukey, "cohort": grp["cohort"].iloc[0], "patient_id": str(grp["patient_id"].iloc[0]), "label": int(grp["label"].iloc[0])})
    return np.asarray(pat_feats, dtype=np.float64), pd.DataFrame(pat_rows)


def run_dataset_id_probe(feats: np.ndarray, pat_df: pd.DataFrame) -> dict:
    """5-fold patient-disjoint L2 logistic Dataset-ID macro-AUROC vs within-cohort malignancy AUROC."""
    assert not (pat_df["cohort"].astype(str) == "").any(), "Zero- invariant violated!"
    cohorts = sorted(pat_df["cohort"].unique())
    c2i = {c: i for i, c in enumerate(cohorts)}
    y_site = pat_df["cohort"].map(c2i).to_numpy(dtype=int)
    y_mal = pat_df["label"].to_numpy(dtype=int)
    strat = y_site * 2 + y_mal
    groups = pat_df["ukey"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5)

    oof_site_probs = np.zeros((len(pat_df), len(cohorts)), dtype=np.float64)
    oof_mal_logits = np.zeros(len(pat_df), dtype=np.float64)
    for tr, te in sgkf.split(feats, strat, groups):
        sc = StandardScaler().fit(feats[tr])
        xtr, xte = sc.transform(feats[tr]), sc.transform(feats[te])
        clf_s = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
        clf_s.fit(xtr, y_site[tr])
        oof_site_probs[te] = clf_s.predict_proba(xte)
        clf_m = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
        clf_m.fit(xtr, y_mal[tr])
        oof_mal_logits[te] = clf_m.decision_function(xte)

    site_aucs = [float(roc_auc_score((y_site == i).astype(int), oof_site_probs[:, i])) for i in range(len(cohorts))]
    within_mal = [float(roc_auc_score(y_mal[y_site == i], oof_mal_logits[y_site == i])) for i in range(len(cohorts))]
    return {
        "n_patients": int(len(pat_df)),
        "cohorts": cohorts,
        "dataset_id_macro_auroc": float(np.mean(site_aucs)),
        "dataset_id_accuracy": float(np.mean(np.argmax(oof_site_probs, axis=1) == y_site)),
        "pooled_malignancy_auroc": float(roc_auc_score(y_mal, oof_mal_logits)),
        "mean_within_cohort_malignancy_auroc": float(np.mean(within_mal)),
    }


def eval_breast_clinical_suite(br_pat: pd.DataFrame) -> dict:
    """Evaluate BrEaST vs Complete Ordinal BI-RADS 4a-4c, Integer 2-5, <10 mm, Pure DCIS, and Dual Calcifications."""
    br_v07 = pd.read_csv(V07_DIR / "derived_preds/breast_b3_lesion_unified.csv")
    br_v07["patient_id"] = br_v07["CaseID"].astype(str)
    br_v07 = br_v07.drop(columns=[c for c in ("logit", "prob") if c in br_v07.columns])
    br_in = br_pat[["patient_id", "logit", "prob"]].copy()
    br_in["patient_id"] = br_in["patient_id"].astype(str)
    m = br_v07.merge(br_in, on="patient_id", how="inner")
    assert len(m) == 252, f"BrEaST merge mismatch: {len(m)}"
    if "is_pure_dcis" not in m.columns:
        diag_s = m["Diagnosis"].fillna("").astype(str)
        m["is_pure_dcis"] = (diag_s.str.contains("DCIS", na=False) & ~diag_s.str.contains("Invasive", na=False)).astype(int)
    assert int((m["is_pure_dcis"] == 1).sum()) == 6, f"Expected 6 pure DCIS cases, got {(m['is_pure_dcis'] == 1).sum()}"
    y = m["label"].to_numpy(dtype=int)
    z = m["logit"].to_numpy(dtype=np.float64)
    bo = m["bir_ord"].to_numpy(dtype=np.float64)
    bi = m["bir_int"].to_numpy(dtype=np.float64)

    bs_252 = make_boot_sets(m["patient_id"].to_numpy(), y, True)
    ai_auc, ai_lo, ai_hi = auc_ci(y, z, bs_252)
    dp_ord = paired_auc(y, z, bo, bs_252)
    dp_int = paired_auc(y, z, bi, bs_252)

    m185 = m[m["birads_str"].isin(["4a", "4b", "4c", "5"])]
    bs_185 = make_boot_sets(m185["patient_id"].to_numpy(), m185["label"].to_numpy(), True)
    dp_185 = paired_auc(m185["label"].to_numpy(), m185["logit"].to_numpy(), m185["bir_ord"].to_numpy(), bs_185)
    m139 = m[m["birads_str"].isin(["4a", "4b", "4c"])]
    bs_139 = make_boot_sets(m139["patient_id"].to_numpy(), m139["label"].to_numpy(), True)
    dp_139 = paired_auc(m139["label"].to_numpy(), m139["logit"].to_numpy(), m139["bir_ord"].to_numpy(), bs_139)

    ben_z = np.sort(z[y == 0])
    thr_iso88 = float(0.5 * (ben_z[-19] + ben_z[-18]))
    pred_iso88 = (z >= thr_iso88).astype(int)

    lt10 = m[m["max_diam_mm"] < 10.0]
    lt10_m = lt10[lt10["label"] == 1]
    dcis = m[m["is_pure_dcis"] == 1]
    calc_flag = (m["Calcifications"].fillna("no").astype(str).str.lower() != "no").astype(int).to_numpy()
    calc_sub = m[calc_flag == 1]
    rho_c, p_c = spearmanr(z, calc_flag)

    return {
        "overall_auroc": float(ai_auc),
        "overall_lo": float(ai_lo),
        "overall_hi": float(ai_hi),
        "delta_vs_ord_252": float(dp_ord["delta"]),
        "delta_vs_ord_252_lo": float(dp_ord["ci_lo"]),
        "delta_vs_ord_252_hi": float(dp_ord["ci_hi"]),
        "p_delong_vs_ord_252": float(dp_ord["p_delong"]),
        "delta_vs_int_252": float(dp_int["delta"]),
        "p_delong_vs_int_252": float(dp_int["p_delong"]),
        "prebiopsy_4a5_auroc": float(roc_auc_score(m185["label"], m185["logit"])),
        "prebiopsy_4a5_delta_ord": float(dp_185["delta"]),
        "prebiopsy_4a5_p_ord": float(dp_185["p_delong"]),
        "birads4_auroc": float(roc_auc_score(m139["label"], m139["logit"])),
        "birads4_delta_ord": float(dp_139["delta"]),
        "birads4_p_ord": float(dp_139["p_delong"]),
        "iso88_overall_sens": float(pred_iso88[y == 1].mean()),
        "iso88_overall_spec": float((1 - pred_iso88[y == 0]).mean()),
        "lt10_auroc": float(roc_auc_score(lt10["label"], lt10["logit"])),
        "lt10_iso88_sens": float((lt10_m["logit"].to_numpy() >= thr_iso88).mean()),
        "pure_dcis_iso88_sens": float((dcis["logit"].to_numpy() >= thr_iso88).mean()),
        "pure_dcis_iso88_tp": int((dcis["logit"].to_numpy() >= thr_iso88).sum()),
        "calc_track_auroc": float(roc_auc_score(calc_flag, z)),
        "calc_track_spearman_rho": float(rho_c),
        "calc_track_spearman_p": float(p_c),
        "within_calc_malig_auroc": float(roc_auc_score(calc_sub["label"], calc_sub["logit"])),
        "calc_iso88_sens": float((calc_sub[calc_sub["label"] == 1]["logit"].to_numpy() >= thr_iso88).mean()),
    }


def eval_synthetic_console_ui_suite(
    models_or_fn: list[nn.Module] | nn.Module | tuple[nn.Module, dict] | Callable[[DataLoader], tuple[pd.DataFrame, pd.DataFrame]],
    df: pd.DataFrame,
    tf,
    device: torch.device,
    is_lp: bool = False,
    is_pil: bool = True,
    cohorts: Iterable[str] | None = None,
    batch_size: int = 64,
    return_patient_dfs: bool = False,
) -> dict[str, dict] | tuple[dict[str, dict], pd.DataFrame]:
    """Evaluate zero-scaling same-canvas synthetic console UI stress test across pure-public cohorts."""
    assert not (df["cohort"].astype(str) == "").any(), "Zero- invariant violated!"
    target_cohorts = list(cohorts) if cohorts is not None else sorted(df["cohort"].astype(str).unique())
    results: dict[str, dict] = {}
    pat_rows: list[pd.DataFrame] = []

    def _run_loader(ldr: DataLoader) -> tuple[pd.DataFrame, pd.DataFrame]:
        if is_lp:
            if callable(models_or_fn):
                return models_or_fn(ldr)
            if isinstance(models_or_fn, tuple) and len(models_or_fn) == 2:
                return infer_lp_from_encoder(models_or_fn[0], models_or_fn[1], ldr, device)
            raise TypeError("When is_lp=True, models_or_fn must be a callable(loader) or (enc, heads) tuple.")
        models_list = models_or_fn if isinstance(models_or_fn, list) else [models_or_fn]
        return infer_ensemble_logits(models_list, ldr, device)

    for cn in target_cohorts:
        assert cn != "", "Zero- invariant violated!"
        sub = df[df["cohort"] == cn].reset_index(drop=True)
        if len(sub) == 0:
            continue
        ldr_clean = DataLoader(FlexImageDataset(sub, tf, mode="whole", is_pil=is_pil), batch_size=batch_size, shuffle=False, num_workers=0)
        ldr_ui = DataLoader(FlexImageDataset(sub, tf, mode="synthetic_ui", is_pil=is_pil), batch_size=batch_size, shuffle=False, num_workers=0)

        f_clean, p_clean = _run_loader(ldr_clean)
        f_ui, p_ui = _run_loader(ldr_ui)

        f_m = f_clean[["image_id", "patient_id", "label", "logit", "prob"]].merge(
            f_ui[["image_id", "logit", "prob"]], on="image_id", suffixes=("_clean", "_ui")
        )
        p_m = p_clean[["patient_id", "label", "logit", "prob"]].merge(
            p_ui[["patient_id", "logit", "prob"]], on="patient_id", suffixes=("_clean", "_ui")
        )
        assert len(f_m) == len(sub) and len(p_m) == len(p_clean), f"Alignment mismatch in synthetic UI suite for {cn}"

        dl_f = np.abs(f_m["logit_ui"].to_numpy() - f_m["logit_clean"].to_numpy())
        dp_f = np.abs(f_m["prob_ui"].to_numpy() - f_m["prob_clean"].to_numpy())
        dl_p = np.abs(p_m["logit_ui"].to_numpy() - p_m["logit_clean"].to_numpy())

        y_p = p_m["label"].to_numpy(dtype=int)
        z_c = p_m["logit_clean"].to_numpy(dtype=np.float64)
        z_u = p_m["logit_ui"].to_numpy(dtype=np.float64)
        auc_c = float(roc_auc_score(y_p, z_c))
        auc_u = float(roc_auc_score(y_p, z_u))
        dl_test = delong_roc_test(y_p, z_u, z_c)

        results[cn] = {
            "cohort": cn,
            "n_frames": int(len(sub)),
            "n_patients": int(len(p_m)),
            "auroc_clean": auc_c,
            "auroc_ui": auc_u,
            "delta_auroc": float(auc_u - auc_c),
            "p_delong": float(dl_test["p_value"]),
            "frame_mean_abs_dlogit": float(dl_f.mean()),
            "frame_median_abs_dlogit": float(np.median(dl_f)),
            "frame_max_abs_dp": float(dp_f.max()),
            "patient_mean_abs_dlogit": float(dl_p.mean()),
        }
        if return_patient_dfs:
            p_m_out = p_m.copy()
            p_m_out.insert(0, "cohort", cn)
            pat_rows.append(p_m_out)

    if return_patient_dfs:
        pat_df = pd.concat(pat_rows, ignore_index=True) if pat_rows else pd.DataFrame()
        return results, pat_df
    return results


def fit_slope_damped(y: np.ndarray, p: np.ndarray, iters: int = 100) -> float:
    """Damped IRLS for logistic calibration slope matching stats::glm(y ~ lp, family=binomial())."""
    y_f = np.asarray(y, dtype=np.float64)
    p_c = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    lp = sp_logit(p_c)
    X = np.column_stack([np.ones(len(y_f)), lp])
    b = np.zeros(2, dtype=np.float64)
    for _ in range(iters):
        eta = np.clip(X @ b, -30.0, 30.0)
        pr = expit(eta)
        w = np.clip(pr * (1.0 - pr), 1e-12, None)
        H = X.T @ (X * w[:, None])
        g = X.T @ (y_f - pr)
        step = np.linalg.solve(H, g)
        max_s = float(np.max(np.abs(step)))
        if max_s > 2.0:
            step *= 2.0 / max_s
        b += step
        if max_s < 1e-11:
            break
    return float(b[1])


def find_youden_logit_thr(y: np.ndarray, logits: np.ndarray) -> float:
    from sklearn.metrics import roc_curve

    fpr, tpr, thrs = roc_curve(y, logits)
    idx = int(np.argmax(tpr - fpr))
    return float(thrs[idx])
