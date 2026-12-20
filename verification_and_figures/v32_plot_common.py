"""Shared Nature / npj Digital Medicine v3.2_npjdm visual system built on ning_style.
Enforces 183 mm double-column layout (7.205 in), unified colorblind-safe Okabe-Ito +
Tol palette across all 8 figures (Figs 1-6 + Figs S1-S2), typographic minus/en-dash,
>=5.5 pt body fonts (strictly zero alphabetic mathtext subscripts), WCAG 2.1 AA
heatmap contrast crossover (lum < 0.192), unified 5-fold mean-logit ResNet-50 curves
from canonical case-level ledgers, 36-patient clustered BUS-UCLM CIs, and zero
private-cohort tokens.
"""
from __future__ import annotations
import os

import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

NING_SCRIPTS = Path("$HOME/.gemini/config/skills/ning_figure/scripts")
if str(NING_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(NING_SCRIPTS))

import ning_style as ns  # noqa: E402

PROJECT = Path(os.environ.get("BUS_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
V32_ROOT = PROJECT / "manuscript/v3.2_npjdm"
DATA_DIR = V32_ROOT / "data"
LEDGER_DIR = DATA_DIR / "case_level_ledgers"
FIG_DIR = V32_ROOT / "figures"

W2 = ns.W2  # 7.205 in (183.0 mm Nature double column)
INK = "#262626"
SUB_INK = "#4A525A"
MID = "#7F7F7F"
RULE_GRAY = "#D0D7DE"
GRID_SUBTLE = "#EAEEF2"
ZEBRA_FILL = "#F6F8FA"
SLATE_HDR = "#57606A"
CRIMSON = "#B2182B"
DEEP_BLUE = "#2166AC"
TEAL_OK = "#0E7A5F"

MODEL_COL = {
    "resnet50_frozen": "#0072B2",
    "effnetb0_frozen": "#009E73",
    "imagenet_vit_lp": "#6C7A89",
    "imagenet_vit_lora": "#1B4F72",
    "effnetb0_direct_stretch": "#2CA089",
    "usfm_lp": "#D55E00",
    "usfm_lora_light": "#E07B39",
    "usfm_lora": "#E69F00",
    "usfm_lora_letterbox": "#B8860B",
    "usfmae_lp": "#7B4EA3",
    "usfmae_lora_light": "#A65194",
    "usfmae_lora": "#CC5588",
    "effnetb0_whole_384": "#0D6E52",
    "effnetb0_bbox_roi20": "#005A32",
    "effnetb0_roi20": "#005A32",
    "usfm_lora_bbox_roi20": "#9A5B00",
    "usfm_lora_roi20": "#9A5B00",
    "birads_ord": "#262626",
    "birads_int": "#7F8C8D",
}

MODEL_TEXT_COL = {
    **MODEL_COL,
    "usfm_lora": "#B37400",
    "usfm_lora_light": "#B85D1F",
}

MODEL_LABEL = {
    "resnet50_frozen": "ResNet-50",
    "effnetb0_frozen": "EfficientNet-B0",
    "imagenet_vit_lp": "ImageNet-ViT-LP",
    "imagenet_vit_lora": "ImageNet-ViT-LoRA",
    "effnetb0_direct_stretch": "EffNet-B0 (224 Stretch)",
    "usfm_lp": "USFM-LP",
    "usfm_lora_light": "USFM-LoRA-light",
    "usfm_lora": "USFM-LoRA",
    "usfm_lora_letterbox": "USFM-LoRA (Letterbox)",
    "usfmae_lp": "USF-MAE-LP",
    "usfmae_lora_light": "USF-MAE-LoRA-light",
    "usfmae_lora": "USF-MAE-LoRA",
    "effnetb0_whole_384": "EffNet-B0 (384 Whole)",
    "effnetb0_bbox_roi20": "EffNet-B0 (ROI +20%)",
    "effnetb0_roi20": "EffNet-B0 (ROI +20%)",
    "usfm_lora_bbox_roi20": "USFM-LoRA (ROI +20%)",
    "usfm_lora_roi20": "USFM-LoRA (ROI +20%)",
}

MODEL_SHORT = {
    "resnet50_frozen": "ResNet-50",
    "effnetb0_frozen": "EffNet-B0",
    "imagenet_vit_lp": "ViT-LP",
    "imagenet_vit_lora": "ViT-LoRA",
    "effnetb0_direct_stretch": "Eff-Stretch",
    "usfm_lp": "USFM-LP",
    "usfm_lora_light": "USFM-light",
    "usfm_lora": "USFM-LoRA",
    "usfm_lora_letterbox": "USFM-Lbox",
    "usfmae_lp": "MAE-LP",
    "usfmae_lora_light": "MAE-light",
    "usfmae_lora": "MAE-LoRA",
    "effnetb0_whole_384": "Eff-384",
    "effnetb0_bbox_roi20": "Eff-ROI+20%",
    "effnetb0_roi20": "Eff-ROI+20%",
    "usfm_lora_bbox_roi20": "USFM-ROI+20%",
    "usfm_lora_roi20": "USFM-ROI+20%",
}

_UCLM_KEY_ALIASES = {
    "effnetb0_bbox_roi20_224": "effnetb0_bbox_roi20",
    "usfm_lora_bbox_roi20_224": "usfm_lora_bbox_roi20",
}


def get_auc_matrix_v32(bundle: dict) -> dict[tuple[str, str], dict[str, float]]:
    out: dict[tuple[str, str], dict[str, float]] = {}
    for r in bundle["table_02_pure_public"]:
        out[(r["cohort"], r["model_key"])] = {
            "auroc": float(r["auroc"]),
            "ci_lo": float(r["auroc_lo"]),
            "ci_hi": float(r["auroc_hi"]),
        }
    for r in bundle["busi_dedup497_24models"]:
        mk = _UCLM_KEY_ALIASES.get(r["model_key"], r["model_key"])
        out[("BUSI_Cairo_dedup497", mk)] = {
            "auroc": float(r["auroc_dedup497"]),
            "ci_lo": float(r["ci_lo_dedup497"]),
            "ci_hi": float(r["ci_hi_dedup497"]),
        }
    for mkey, coh_map in bundle["p0_and_ladder_cis"].items():
        for coh, d in coh_map.items():
            if coh == "BUS_UCLM_2025":
                continue
            out[(coh, mkey)] = {
                "auroc": float(d["auroc"]),
                "ci_lo": float(d["ci_lo"]),
                "ci_hi": float(d["ci_hi"]),
            }
    for r in bundle["v32_bus_uclm_36pat_cluster_boot"]["models_24"]:
        mk = _UCLM_KEY_ALIASES.get(r["model_key"], r["model_key"])
        out[("BUS_UCLM_2025", mk)] = {
            "auroc": float(r["auroc"]),
            "ci_lo": float(r["cluster36_ci_lo"]),
            "ci_hi": float(r["cluster36_ci_hi"]),
        }
    return out


def init_fig(height_in: float) -> plt.Figure:
    fig = ns.make_figure(height_in=height_in, width="double", journal="nature", apply_style=True)
    plt.rcParams["mathtext.default"] = "regular"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.size"] = 6.2
    plt.rcParams["xtick.labelsize"] = 5.8
    plt.rcParams["ytick.labelsize"] = 5.8
    plt.rcParams["legend.fontsize"] = 5.6
    return fig


def add_ax(fig: plt.Figure, x: float, y: float, w: float, h: float, **kw) -> plt.Axes:
    return ns.add_ax(fig, x, y, w, h, **kw)


def clean_ax(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(colors=INK, width=0.6, length=2.6, labelsize=5.8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_SUBTLE, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def add_panel_header(
    fig: plt.Figure,
    x_in: float,
    y_in: float,
    H: float,
    tag: str,
    title: str,
    tag_dx: float = -0.18,
    fontsize: float = 6.5,
) -> None:
    tx = max(0.10, x_in + tag_dx)
    fig.text(tx / W2, y_in / H, tag, fontsize=8.8, fontweight="bold", color=INK, va="bottom", ha="left")
    fig.text(x_in / W2, y_in / H, title, fontsize=fontsize, fontweight="bold", color=INK, va="bottom", ha="left")


def fmt_minus(val: float, digits: int = 3, signed: bool = False) -> str:
    s = f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"
    return s.replace("-", "−")


def fmt_p_compact(p: float | None, prefix: str = "P") -> str:
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{prefix}<0.0001" if prefix else "<0.0001"
    if p < 0.001:
        return f"{prefix}={p:.4f}" if prefix else f"{p:.4f}"
    if p < 0.20:
        return f"{prefix}={p:.3f}" if prefix else f"{p:.3f}"
    return f"{prefix}={p:.2f}" if prefix else f"{p:.2f}"


def show_ultrasound_with_mask(
    ax: plt.Axes,
    img_arr: np.ndarray,
    mask_path: str | None = None,
    show_contour: bool = True,
    contour_color: str = "#FFD166",
    contour_lw: float = 0.85,
) -> None:
    h, w = img_arr.shape[:2]
    ax.imshow(img_arr, aspect="equal", extent=[0, w, h, 0])
    if show_contour and mask_path and Path(mask_path).is_file():
        msk = np.asarray(Image.open(mask_path))
        m2 = (msk[..., 0] if msk.ndim == 3 else msk) > 0
        if m2.any():
            ax.contour(
                m2.astype(float), levels=[0.5], colors=[contour_color], linewidths=[contour_lw],
                linestyles=["--"], origin="upper", extent=[0, w, h, 0], zorder=4,
            )
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#4A525A")
        sp.set_linewidth(0.65)


def save_v32_figure(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ns.save_figure(
        fig,
        out_dir=FIG_DIR,
        name=stem,
        formats=("pdf", "png", "preview"),
        dpi=600,
        preview_dpi=220,
        journal="nature",
        close=True,
    )


def draw_chance_bars(
    ax: plt.Axes,
    xs: Sequence[float] | np.ndarray,
    vals: Sequence[float] | np.ndarray,
    width: float,
    color: str | Sequence[str],
    yerr: Sequence | np.ndarray | None = None,
    baseline: float = 0.50,
    edgecolor: str = "white",
    lw: float = 0.55,
    hatch: str | None = None,
    alpha: float = 0.92,
    zorder: float = 3,
    cap_size: float = 1.3,
):
    xs_arr = np.asarray(xs, dtype=float)
    vals_arr = np.asarray(vals, dtype=float)
    heights = vals_arr - float(baseline)
    bars = ax.bar(
        xs_arr, heights, width=width, bottom=baseline, color=color,
        edgecolor=edgecolor, linewidth=lw, hatch=hatch, alpha=alpha, zorder=zorder,
    )
    if yerr is not None:
        yerr_arr = np.clip(np.asarray(yerr, dtype=float), 0.0, None)
        ax.errorbar(
            xs_arr, vals_arr, yerr=yerr_arr, fmt="none", ecolor=INK,
            elinewidth=0.75, capsize=cap_size, capthick=0.65, zorder=zorder + 1,
        )
    return bars


def draw_annotated_heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    labels: list[list[str]] | np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    cmap,
    norm,
    highlight_mask: np.ndarray | None = None,
    highlight_color: str = "#262626",
    highlight_lw: float = 1.3,
    cell_fs: float = 5.5,
    na_text: str = "—",
    row_dividers: Sequence[float] | None = None,
    col_dividers: Sequence[float] | None = None,
    xtick_top: bool = True,
) -> None:
    vals = np.asarray(values, dtype=float)
    nrows, ncols = vals.shape
    ax.set_xlim(-0.5, ncols - 0.5)
    ax.set_ylim(-0.5, nrows - 0.5)
    ax.invert_yaxis()

    for ri in range(nrows):
        for ci in range(ncols):
            val = vals[ri, ci]
            lbl_raw = labels[ri][ci]
            if not np.isfinite(val):
                ax.add_patch(Rectangle((ci - 0.455, ri - 0.445), 0.91, 0.89, facecolor="#ECEFF2", edgecolor="#CBD5E1", linewidth=0.55, zorder=2))
                lbl = str(lbl_raw) if (lbl_raw is not None and str(lbl_raw) != "") else na_text
                ax.text(ci, ri, lbl, ha="center", va="center", fontsize=cell_fs, color=SUB_INK, linespacing=1.12, zorder=4)
            else:
                rgba = cmap(float(np.clip(norm(val), 0.0, 1.0)))
                r, g, b = rgba[:3]
                r_lin = r / 12.92 if r <= 0.04045 else ((r + 0.055) / 1.055) ** 2.4
                g_lin = g / 12.92 if g <= 0.04045 else ((g + 0.055) / 1.055) ** 2.4
                b_lin = b / 12.92 if b <= 0.04045 else ((b + 0.055) / 1.055) ** 2.4
                lum = 0.2126 * r_lin + 0.7152 * g_lin + 0.0722 * b_lin
                tc = "white" if lum < 0.192 else ("#111111" if lum < 0.42 else INK)
                is_hl = bool(highlight_mask is not None and highlight_mask[ri, ci])
                ax.add_patch(Rectangle((ci - 0.455, ri - 0.445), 0.91, 0.89, facecolor=rgba, edgecolor=(highlight_color if is_hl else "white"), linewidth=(highlight_lw if is_hl else 0.6), zorder=(3.5 if is_hl else 2)))
                ax.text(ci, ri, str(lbl_raw), ha="center", va="center", fontsize=cell_fs, fontweight=("bold" if is_hl else "normal"), color=tc, linespacing=1.12, zorder=4)

    if row_dividers:
        for y_d in row_dividers:
            ax.axhline(y_d, color=INK, linewidth=0.85, zorder=5)
    if col_dividers:
        for x_d in col_dividers:
            ax.axvline(x_d, color=INK, linewidth=0.85, zorder=5)

    tick_fs = max(5.5, float(cell_fs))
    ax.set_yticks(np.arange(nrows))
    ax.set_yticklabels(row_labels, fontsize=tick_fs, fontweight="bold", color=INK)
    ax.set_xticks(np.arange(ncols))
    ax.set_xticklabels(col_labels, fontsize=tick_fs, fontweight="bold", color=INK)
    if xtick_top:
        ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def load_breast_roc_curves(bundle: dict) -> dict[str, dict]:
    """Compute exact BrEaST (n=252) ROC curves directly from unified v3.2 case ledger."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score, roc_curve

    df = pd.read_csv(LEDGER_DIR / "case_ledger_breast_n252.csv")
    y = df["label"].to_numpy(dtype=int)
    expected = {r["model_key"]: float(r["auroc"]) for r in bundle["table_02_pure_public"] if r["cohort"] == "BrEaST"}
    out: dict[str, dict] = {}
    for key, col in [("birads_ord", "birads_ordinal_6level"), ("birads_int", "birads_collapsed_integer")]:
        sc = df[col].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, sc)
        out[key] = {"fpr": fpr, "tpr": tpr, "auroc": float(roc_auc_score(y, sc))}
    for mk in ("resnet50_frozen", "effnetb0_frozen", "usfm_lp", "usfm_lora", "usfmae_lp", "usfmae_lora"):
        sc = df[f"logit_{mk}"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, sc)
        auc = float(roc_auc_score(y, sc))
        assert abs(auc - expected[mk]) < 1e-9, f"BrEaST ROC mismatch for {mk}: {auc} vs {expected[mk]}"
        out[mk] = {"fpr": fpr, "tpr": tpr, "auroc": auc}
    return out


def load_whu_roc_curves(bundle: dict) -> dict[str, dict]:
    """Compute exact BUSI-WHU (n=816) ROC curves directly from unified v3.2 case ledger."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score, roc_curve

    df = pd.read_csv(LEDGER_DIR / "case_ledger_busi_whu_n816.csv")
    y = df["label"].to_numpy(dtype=int)
    expected = {r["model_key"]: float(r["auroc"]) for r in bundle["table_02_pure_public"] if r["cohort"] == "BUSI-WHU"}
    expected["imagenet_vit_lora"] = float(bundle["p0_and_ladder_cis"]["imagenet_vit_lora"]["BUSI-WHU"]["auroc"])
    out: dict[str, dict] = {}
    for mk in ("resnet50_frozen", "effnetb0_frozen", "usfm_lp", "usfm_lora", "usfmae_lp", "usfmae_lora", "imagenet_vit_lora"):
        sc = df[f"logit_{mk}"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, sc)
        auc = float(roc_auc_score(y, sc))
        assert abs(auc - expected[mk]) < 1e-6, f"WHU ROC mismatch for {mk}: {auc} vs {expected[mk]}"
        out[mk] = {"fpr": fpr, "tpr": tpr, "auroc": auc, "n": int(len(y)), "n_mal": int(y.sum())}
    return out
