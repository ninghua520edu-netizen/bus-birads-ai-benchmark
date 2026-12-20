"""Main Figures 4–6 for Paper 1 v3.2_npjdm (Scheme A + Option A unified ResNet-50).
  - Fig. 4: Fig4_fixed_masking_ui_flips_datasetid (R3-M3 bidirectional UI flip context)
  - Fig. 5: Fig5_dual_operating_points_and_roi (R1-M4 target-derived label + R3-m1 DCIS labels)
  - Fig. 6: Fig6_model_calibration_and_incremental_dca (R1-M5 & R3-M4 stratified vs random majority wins)
"""
from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

PROJECT = Path(os.environ.get("BUS_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
S1_SCRIPTS = PROJECT / "analysis/experiments/paper1_v2_p0_p2_supplements"
if str(S1_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(S1_SCRIPTS))
import common_p0_p2 as cp  # noqa: E402

from v32_plot_common import (  # noqa: E402
    CRIMSON,
    DEEP_BLUE,
    GRID_SUBTLE,
    INK,
    MID,
    MODEL_COL,
    MODEL_SHORT,
    MODEL_TEXT_COL,
    RULE_GRAY,
    SLATE_HDR,
    SUB_INK,
    W2,
    add_ax,
    add_panel_header,
    clean_ax,
    draw_annotated_heatmap,
    draw_chance_bars,
    fmt_minus,
    get_auc_matrix_v32,
    init_fig,
    save_v32_figure,
    show_ultrasound_with_mask,
)


def _fixed_box_coords(img_path: str, mask_path: str, box_frac: float = 0.50) -> tuple[int, int, int, int]:
    img = np.asarray(Image.open(img_path).convert("RGB"))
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
    return x0, y0, bw, bh


def build_fig4(bundle: dict) -> None:
    fb_cov = {(r["cohort_v32"], r["model_key"]): r for r in bundle["v32_fixedbox50_coverage_and_subsets"]}
    pos_base = {(r["cohort_v32"], r["subset"], r["baseline_name"]): r for r in bundle["v32_fixedbox50_position_baselines"]}
    glm_by = {(r["cohort"], r["model_key"]): r for r in bundle["size_adjusted_glm_3cohorts_ci"]}
    flips_ydn = [r for r in bundle["v32_synthetic_ui_threshold_flips"]["rows"] if r["operating_point"] == "locked_oof_youden"]
    ui_frame_dlogit = {
        (r["cohort"], r["model_key"]): float(r["frame_mean_abs_dlogit"])
        for r in (list(bundle["synthetic_ui_br_whu"]) + list(bundle["synthetic_ui_busi497"]))
    }
    did_rows = {r["model_key"]: r for r in bundle["dataset_id_pure_public_3coh"]}
    p6 = bundle["primary_6"]

    cases = {c["case_role"]: c for c in bundle["selected_authentic_cases_v32"]["cases"]}
    c66 = cases["Case4_CF_and_SynUI_Demo"]
    img_p, msk_p = c66["image_path"], c66["mask_path"]

    H = 8.35
    fig = init_fig(H)

    add_panel_header(
        fig, 0.24, 8.05, H, "a",
        f"Authentic BrEaST Case {c66['CaseID']} ({c66['Diagnosis']}, BI-RADS {c66['BIRADS']}, {c66['max_diam_mm']:.1f} mm): masking & UI strip",
    )
    strip_specs = [
        ("1. Whole B-mode", cp.make_cf_rgb(img_p, msk_p, None, "whole"), True, False),
        ("2. Background-only", cp.make_cf_rgb(img_p, msk_p, None, "background"), True, False),
        ("3. BBox-fill", cp.make_cf_rgb(img_p, msk_p, None, "bbox_fill"), True, False),
        ("4. Fixed-Box-50%", cp.make_fixed_box_erased_rgb(img_p, msk_p, box_frac=0.50), True, True),
        ("5. Synthetic UI (0-zoom)", cp.make_cf_rgb(img_p, msk_p, None, "synthetic_ui"), True, False),
    ]
    w_img, h_img, gap_img = 1.28, 1.20, 0.12
    x_start = (W2 - (5 * w_img + 4 * gap_img)) / 2.0
    bx0, by0, bbw, bbh = _fixed_box_coords(img_p, msk_p, box_frac=0.50)

    for idx, (lbl, arr, show_c, show_fbox) in enumerate(strip_specs):
        ax_i = add_ax(fig, x_start + idx * (w_img + gap_img), 6.52, w_img, h_img)
        show_ultrasound_with_mask(ax_i, arr, msk_p if show_c else None, show_contour=show_c, contour_lw=0.9)
        if show_fbox:
            ax_i.add_patch(Rectangle((bx0, by0), bbw, bbh, fill=False, edgecolor="#38BDF8", ls=":", lw=1.1, zorder=5))
        ax_i.set_title(lbl, fontsize=5.7, fontweight="bold", color=INK, pad=2.8)

    fig.text(
        0.5, 6.26 / H,
        f"Case {c66['CaseID']} (CC BY 4.0): yellow dashed contour = reference lesion mask; cyan dotted box = Fixed-Box-50% (25% area); Synthetic UI mean |Δlogit| = {c66['mean_abs_dlogit_ui_primary6']:.2f}.",
        ha="center", va="bottom", fontsize=5.5, color=SUB_INK,
    )

    add_panel_header(fig, 0.38, 5.96, H, "b", "Discrimination after fixed-area masking (50%×50% box)")
    ax_lb = add_ax(fig, 0.44, 5.66, 3.98, 0.24)
    ax_lb.axis("off")
    handles_b = [
        Patch(facecolor=INK, edgecolor="white", linewidth=0.55, alpha=0.90, label="Full cohort (solid)"),
        Patch(facecolor=INK, edgecolor="white", linewidth=0.55, hatch="///", alpha=0.82, label="100% covered (hatched)"),
        Patch(facecolor="#57606A", edgecolor="white", linewidth=0.55, alpha=0.92, label="Pos-only baseline (7th slot)"),
    ]
    ax_lb.legend(handles=handles_b, loc="center", ncol=3, frameon=False, fontsize=5.5, handlelength=1.15, handletextpad=0.28, columnspacing=1.00)

    cohs_b = [("BrEaST", "BrEaST"), ("BUSI-WHU", "BUSI-WHU"), ("BUSI_Cairo_dedup497", "BUSI Cairo")]
    xb0, wb, gb = 0.50, 1.24, 0.14
    short_b_map = {"resnet50_frozen": "R50", "effnetb0_frozen": "EffNet", "usfm_lp": "USFM-LP", "usfm_lora": "USFM-LoRA", "usfmae_lp": "MAE-LP", "usfmae_lora": "MAE-LoRA"}
    slots_b = [(mk, short_b_map[mk], MODEL_COL[mk]) for mk, _ in p6] + [("pos_only", "Pos-only", "#57606A")]
    xs_b = np.arange(len(slots_b), dtype=float)
    bw_b = 0.37

    for ci, (ckey, clbl) in enumerate(cohs_b):
        ax_bi = add_ax(fig, xb0 + ci * (wb + gb), 3.74, wb, 1.62)
        clean_ax(ax_bi, grid_axis="y")
        ax_bi.axhline(0.50, color=MID, ls="--", lw=0.85, zorder=2)
        meta_r = fb_cov[(ckey, "resnet50_frozen")]
        res_pct, n_fc, n_tot = float(meta_r["units_residual_pct"]), int(meta_r["units_fully_covered"]), int(meta_r["units"])
        full_vals, full_lo, full_hi, cols_b, cov_vals, cov_lo, cov_hi = [], [], [], [], [], [], []
        for skey, _, scol in slots_b:
            if skey == "pos_only":
                p_full = pos_base[(ckey, "full_cohort", "box_pos_only_observable")]
                p_cov = pos_base[(ckey, "fully_covered_only", "box_pos_only_observable")]
                fv, flo, fhi = float(p_full["oof_auroc"]), float(p_full["ci95_lo"]), float(p_full["ci95_hi"])
                cv, clo, chi = float(p_cov["oof_auroc"]), float(p_cov["ci95_lo"]), float(p_cov["ci95_hi"])
            else:
                r = fb_cov[(ckey, skey)]
                fv, flo, fhi = float(r["full_auroc"]), float(r["full_ci95_lo"]), float(r["full_ci95_hi"])
                cv, clo, chi = float(r["fully_covered_auroc"]), float(r["fully_covered_ci95_lo"]), float(r["fully_covered_ci95_hi"])
            full_vals.append(fv); full_lo.append(max(0.0, fv - flo)); full_hi.append(max(0.0, fhi - fv))
            cov_vals.append(cv); cov_lo.append(max(0.0, cv - clo)); cov_hi.append(max(0.0, chi - cv))
            cols_b.append(scol)
        draw_chance_bars(ax_bi, xs_b - bw_b / 2.0, full_vals, width=bw_b, color=cols_b, yerr=[full_lo, full_hi], baseline=0.50, edgecolor="white", lw=0.5, alpha=0.92, zorder=3, cap_size=0.95)
        draw_chance_bars(ax_bi, xs_b + bw_b / 2.0, cov_vals, width=bw_b, color=cols_b, yerr=[cov_lo, cov_hi], baseline=0.50, edgecolor="white", lw=0.5, hatch="///", alpha=0.82, zorder=3, cap_size=0.95)
        ax_bi.axvline(5.5, color=RULE_GRAY, ls=":", lw=0.8, zorder=1.5)
        ax_bi.set_xlim(-0.58, len(slots_b) - 0.42)
        ax_bi.set_ylim(0.34, 0.85)
        ax_bi.set_yticks([0.40, 0.50, 0.60, 0.70, 0.80])
        ax_bi.set_xticks(xs_b)
        ax_bi.set_xticklabels([slbl for _, slbl, _ in slots_b], fontsize=5.5, fontweight="bold", rotation=45, ha="right", rotation_mode="anchor")
        ax_bi.set_title(f"{clbl} ({n_tot}→{n_fc})\n{res_pct:.1f}% residual", fontsize=5.55, fontweight="bold", color=INK, pad=2.5)
        if ci == 0:
            ax_bi.set_ylabel("Fixed-Box-50% AUROC", fontsize=5.8, fontweight="bold")
        else:
            ax_bi.set_yticklabels([])

    add_panel_header(fig, 4.74, 5.96, H, "c", "Size-adj. BBox-fill (OR / SD)")
    cohs_c_hm = [("BrEaST", "BrEaST\n(252)"), ("BUSI-WHU", "BUSI-WHU\n(816)"), ("BUSI_Cairo_dedup497", "BUSI Cairo\n(497)")]
    mat_c = np.zeros((len(p6), len(cohs_c_hm)), dtype=float)
    lbl_c, hl_c = [], np.zeros_like(mat_c, dtype=bool)
    for ri, (mk, _) in enumerate(p6):
        row_l = []
        for ci, (ck, _) in enumerate(cohs_c_hm):
            gr = glm_by[(ck, mk)]
            or_v, lo, hi, p_w = float(gr["adj_or_per_sd_bbox"]), float(gr["or_ci_lo"]), float(gr["or_ci_hi"]), float(gr["adj_wald_p"])
            mat_c[ri, ci] = float(np.log(or_v))
            hl_c[ri, ci] = bool(p_w < 0.05)
            row_l.append(f"{or_v:.2f}\n({lo:.2f}–{hi:.2f})")
        lbl_c.append(row_l)

    ax_c = add_ax(fig, 5.22, 4.02, 1.80, 1.54)
    norm_c = TwoSlopeNorm(vmin=-1.65, vcenter=0.0, vmax=1.65)
    draw_annotated_heatmap(ax_c, values=mat_c, labels=lbl_c, row_labels=[short_b_map[mk] for mk, _ in p6], col_labels=[cl for _, cl in cohs_c_hm], cmap=plt.cm.RdBu_r, norm=norm_c, highlight_mask=hl_c, highlight_color=INK, highlight_lw=1.3, cell_fs=5.5, xtick_top=True)
    ax_cb_c = add_ax(fig, 5.22, 3.66, 1.80, 0.11)
    sm_c = plt.cm.ScalarMappable(cmap=plt.cm.RdBu_r, norm=norm_c)
    sm_c.set_array([])
    cb_c = fig.colorbar(sm_c, cax=ax_cb_c, orientation="horizontal")
    cb_c.set_ticks([-1.5, -0.75, 0.0, 0.75, 1.5])
    cb_c.set_ticklabels(["−1.5", "−0.75", "0", "+0.75", "+1.5"])
    cb_c.ax.tick_params(labelsize=5.5, length=2.0, width=0.55, color=INK, pad=1.5)
    cb_c.outline.set_linewidth(0.55); cb_c.outline.set_edgecolor(INK)
    cb_c.set_label("log(OR) [OR < 1 blue · OR > 1 red]\nbold box: Wald P < 0.05", fontsize=5.5, fontweight="bold", color=INK, labelpad=2.5)

    # Panel d: Zero-zoom UI threshold-crossing flips showing bidirectional net FP/FN changes (R3-M3)
    add_panel_header(fig, 0.38, 2.74, H, "d", "Zero-zoom UI flips (locked Youden; bidirectional)")
    ax_d = add_ax(fig, 0.56, 0.58, 3.24, 1.98)
    clean_ax(ax_d, grid_axis="both")
    coh_markers = {"BrEaST": "o", "BUSI-WHU": "s", "BUSI_Cairo_dedup497": "^"}
    zord_sym = {"s": 3.8, "o": 4.2, "^": 4.6}
    for r in flips_ydn:
        mk = r["model_key"]
        col = MODEL_COL.get(mk, "#4A525A")
        sym = coh_markers[r["cohort"]]
        x_dl, y_fp = ui_frame_dlogit[(r["cohort"], mk)], float(r["flip_rate_pct"])
        sig = float(r["p_delong"]) < 0.05
        ax_d.scatter(x_dl, y_fp, c=col, marker=sym, s=28 if sig else 22, alpha=0.88, edgecolor=INK if sig else "white", linewidth=0.90 if sig else 0.45, zorder=zord_sym[sym])

    flips_lookup = {(r["cohort"], r["model_key"]): r for r in flips_ydn}
    callouts_d = [
        ("BrEaST", "imagenet_vit_lp", "ViT-LP (BrEaST)", (-0.12, -2.6), "right", "top"),
        ("BUSI-WHU", "imagenet_vit_lp", "ViT-LP (WHU)", (-0.06, +5.4), "right", "bottom"),
        ("BUSI_Cairo_dedup497", "imagenet_vit_lp", "ViT-LP (Cairo)", (+0.05, -6.2), "center", "top"),
        ("BUSI-WHU", "usfm_lp", "USFM-LP (WHU)", (-0.22, +3.6), "right", "bottom"),
        ("BUSI-WHU", "usfmae_lp", "MAE-LP (WHU)", (+0.26, -5.8), "left", "top"),
    ]
    for ck, mk, tag, (dx, dy), ha_s, va_s in callouts_d:
        r = flips_lookup[(ck, mk)]
        xv, yv = ui_frame_dlogit[(ck, mk)], float(r["flip_rate_pct"])
        net_fp, net_fn = int(r["net_fp_change"]), int(r["net_fn_change"])
        nfp_s = f"+{net_fp}" if net_fp >= 0 else f"−{abs(net_fp)}"
        nfn_s = f"+{net_fn}" if net_fn >= 0 else f"−{abs(net_fn)}"
        lbl = f"{tag}: {yv:.1f}%\n(net {nfp_s} FP, {nfn_s} FN)"
        ax_d.annotate(
            lbl, xy=(xv, yv), xytext=(xv + dx, yv + dy), ha=ha_s, va=va_s,
            fontsize=5.5, fontweight="bold", color=MODEL_TEXT_COL.get(mk, INK),
            bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.86),
            arrowprops=dict(arrowstyle="-", color=MID, lw=0.65), zorder=6,
        )

    ax_d.set_xlim(0.55, 2.86)
    ax_d.set_ylim(-1.5, 55.0)
    ax_d.set_xlabel("Frame mean |Δlogit| (UI vs Clean)", fontsize=5.8, fontweight="bold")
    ax_d.set_ylabel("Threshold-crossing flip rate (%)", fontsize=5.8, fontweight="bold")
    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc="#4A525A", mec="white", ms=4.0, label="BrEaST"),
        Line2D([0], [0], marker="s", color="none", mfc="#4A525A", mec="white", ms=3.8, label="WHU"),
        Line2D([0], [0], marker="^", color="none", mfc="#4A525A", mec="white", ms=4.0, label="Cairo"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=INK, mew=0.95, ms=4.0, label="ΔAUC P<0.05"),
    ]
    ax_d.legend(handles=leg_d, loc="upper left", frameon=True, facecolor="white", edgecolor="none", fontsize=5.5, handletextpad=0.2, labelspacing=0.25)

    # Panel e: 8-encoder Dataset-ID vs malignancy
    add_panel_header(fig, 4.24, 2.74, H, "e", "Pure-public 3-cohort Dataset-ID vs malignancy")
    ax_le = add_ax(fig, 4.06, 2.44, 3.00, 0.24)
    ax_le.axis("off")
    leg_e = [
        Patch(facecolor=CRIMSON, edgecolor="white", linewidth=0.5, alpha=0.92, label="Whole Data-ID"),
        Patch(facecolor="#0072B2", edgecolor="white", linewidth=0.5, alpha=0.92, label="Tight-ROI Data-ID"),
        Patch(facecolor="#009E73", edgecolor="white", linewidth=0.5, alpha=0.92, label="Within-Cohort Malig."),
    ]
    ax_le.legend(handles=leg_e, loc="center", ncol=3, frameon=False, fontsize=5.5, handlelength=1.0, handletextpad=0.25, columnspacing=0.95)

    ax_e = add_ax(fig, 4.52, 0.80, 2.50, 1.56)
    clean_ax(ax_e, grid_axis="y")
    ax_e.axhline(0.50, color=MID, ls="--", lw=0.85, zorder=2)
    enc_keys_e = [
        ("resnet50_frozen", "ResNet-50"), ("effnetb0_frozen", "EffNet-B0"), ("usfm_lp", "USFM-LP"),
        ("usfm_lora", "USFM-LoRA"), ("usfmae_lp", "MAE-LP"), ("usfmae_lora", "MAE-LoRA"),
        ("effnetb0_bbox_roi20_224", "Eff-ROI+20%"), ("usfm_lora_bbox_roi20_224", "USFM-ROI+20%"),
    ]
    xs_w, bw_e3 = np.arange(6, dtype=float), 0.24
    draw_chance_bars(ax_e, xs_w - bw_e3, [float(did_rows[ek]["whole_dataset_id_macro_auroc"]) for ek, _ in enc_keys_e[:6]], width=bw_e3, color=CRIMSON, baseline=0.50, edgecolor="white", lw=0.45, alpha=0.92, zorder=3)
    draw_chance_bars(ax_e, xs_w, [float(did_rows[ek]["roi_dataset_id_macro_auroc"]) for ek, _ in enc_keys_e[:6]], width=bw_e3, color="#0072B2", baseline=0.50, edgecolor="white", lw=0.45, alpha=0.92, zorder=3)
    draw_chance_bars(ax_e, xs_w + bw_e3, [float(did_rows[ek]["roi_mean_within_mal_auroc"]) for ek, _ in enc_keys_e[:6]], width=bw_e3, color="#009E73", baseline=0.50, edgecolor="white", lw=0.45, alpha=0.92, zorder=3)
    xs_r, bw_e2 = np.array([6.0, 7.0], dtype=float), 0.28
    draw_chance_bars(ax_e, xs_r - bw_e2 / 2.0, [float(did_rows[ek]["roi_dataset_id_macro_auroc"]) for ek, _ in enc_keys_e[6:]], width=bw_e2, color="#0072B2", baseline=0.50, edgecolor="white", lw=0.45, alpha=0.92, zorder=3)
    draw_chance_bars(ax_e, xs_r + bw_e2 / 2.0, [float(did_rows[ek]["roi_mean_within_mal_auroc"]) for ek, _ in enc_keys_e[6:]], width=bw_e2, color="#009E73", baseline=0.50, edgecolor="white", lw=0.45, alpha=0.92, zorder=3)
    ax_e.axvline(5.5, color=INK, ls="--", lw=0.85, zorder=4)
    ax_e.text(6.5, 1.015, "ROI-trained", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=SUB_INK)
    ax_e.set_xlim(-0.55, 7.55); ax_e.set_ylim(0.50, 1.06); ax_e.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax_e.set_xticks(np.arange(len(enc_keys_e)))
    ax_e.set_xticklabels([lbl for _, lbl in enc_keys_e], fontsize=5.5, fontweight="bold", rotation=40, ha="right", rotation_mode="anchor")
    ax_e.set_ylabel("Out-of-sample AUROC", fontsize=5.8, fontweight="bold")

    save_v32_figure(fig, "Fig4_fixed_masking_ui_flips_datasetid")


def build_fig5(bundle: dict) -> None:
    sub_by = {(r["subgroup_id"], r["model_key"]): r for r in bundle["v32_breast_subgroups_dual_op_13models"]}
    calc_by = {r["model_key"]: r for r in bundle["v32_breast_calc_explicit25_13models"]}
    auc_map = get_auc_matrix_v32(bundle)
    ord_br = float(bundle["breast_clinical_refs"]["ord_birads"]["auroc"])

    H = 7.45
    fig = init_fig(H)
    m8 = [
        ("resnet50_frozen", "ResNet-50"), ("effnetb0_frozen", "EffNet-B0"), ("usfm_lp", "USFM-LP"),
        ("usfm_lora", "USFM-LoRA"), ("usfmae_lp", "MAE-LP"), ("usfmae_lora", "MAE-LoRA"),
        ("effnetb0_bbox_roi20", "Eff-ROI+20%"), ("usfm_lora_bbox_roi20", "USFM-ROI+20%"),
    ]

    add_panel_header(fig, 0.24, 7.15, H, "a", "BrEaST subgroup sensitivity: source OOF Youden vs target-derived 88.3% spec. (%, TP/N)")
    strata_a = [
        ("size_lt10", "<10 mm\n(20M)"),
        ("dcis_flag6", "DCIS broad\n(6M)"),
        ("dcis_strict4", "Pure DCIS*\n(4M)"),
        ("calc_explicit25", "Expl. Calc.\n(17M)"),
        ("tissue_fibroglandular", "Dense\n(25M)"),
    ]
    mat_ydn = np.zeros((len(m8), len(strata_a)), dtype=float)
    mat_iso = np.zeros((len(m8), len(strata_a)), dtype=float)
    lbl_ydn, lbl_iso = [], []
    youden_specs = [100.0 * float(sub_by[("overall", mk)]["locked_oof_youden_spec"]) for mk, _ in m8]
    for ri, (mk, _) in enumerate(m8):
        ry, r8 = [], []
        for ci, (sid, _) in enumerate(strata_a):
            r = sub_by[(sid, mk)]
            n_m = int(r["n_malignant"])
            sy, s8 = 100.0 * float(r["locked_oof_youden_sens"]), 100.0 * float(r["iso88_sens"])
            tpy, tp8 = int(r["locked_oof_youden_tp"]), int(r["iso88_tp"])
            mat_ydn[ri, ci] = sy; mat_iso[ri, ci] = s8
            ry.append(f"{sy:.0f}%\n({tpy}/{n_m})")
            r8.append(f"{s8:.0f}%\n({tp8}/{n_m})")
        lbl_ydn.append(ry); lbl_iso.append(r8)

    norm_a = Normalize(vmin=15.0, vmax=100.0)
    ax_a1 = add_ax(fig, 0.98, 4.32, 2.90, 2.28)
    ax_a2 = add_ax(fig, 4.08, 4.32, 2.90, 2.28)
    draw_annotated_heatmap(ax_a1, values=mat_ydn, labels=lbl_ydn, row_labels=[lbl for _, lbl in m8], col_labels=[st for _, st in strata_a], cmap=plt.cm.YlGnBu, norm=norm_a, cell_fs=5.5, row_dividers=[5.5], xtick_top=True)
    draw_annotated_heatmap(ax_a2, values=mat_iso, labels=lbl_iso, row_labels=["" for _ in m8], col_labels=[st for _, st in strata_a], cmap=plt.cm.YlGnBu, norm=norm_a, cell_fs=5.5, row_dividers=[5.5], xtick_top=True)
    ax_a2.set_yticklabels([])

    fig.text((0.98 + 2.90 / 2.0) / W2, 6.91 / H, f"Source OOF Youden (BrEaST spec. {min(youden_specs):.0f}%–{max(youden_specs):.0f}%)", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=INK)
    fig.text((4.08 + 2.90 / 2.0) / W2, 6.91 / H, "Target-Derived 88.3% Spec. (18/154 FPs)", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=INK)

    ax_cb_a = add_ax(fig, 2.20, 3.98, 3.30, 0.11)
    sm_a = plt.cm.ScalarMappable(cmap=plt.cm.YlGnBu, norm=norm_a)
    sm_a.set_array([])
    cb_a = fig.colorbar(sm_a, cax=ax_cb_a, orientation="horizontal")
    cb_a.set_ticks([20, 40, 60, 80, 100]); cb_a.set_ticklabels(["20%", "40%", "60%", "80%", "100%"])
    cb_a.ax.tick_params(labelsize=5.5, length=2.0, width=0.55, color=INK, pad=1.5)
    cb_a.outline.set_linewidth(0.55); cb_a.outline.set_edgecolor(INK)
    cb_a.set_label("Subgroup sensitivity (%) · *Pure DCIS (4M) is a strict subset of DCIS broad (6M, incl. 2 co-listed papillary)", fontsize=5.5, fontweight="bold", color=INK, labelpad=2.0)

    add_panel_header(fig, 0.24, 3.44, H, "b", "Explicit calcification audit (n = 25; excl. 2 indefinable)")
    ax_lb = add_ax(fig, 0.24, 3.06, 3.16, 0.34); ax_lb.axis("off")
    leg_b = [
        Patch(facecolor=SLATE_HDR, edgecolor="white", linewidth=0.5, alpha=0.92, label="Score–flag assoc. (n=250; *P<0.05)"),
        Patch(facecolor=SLATE_HDR, edgecolor="white", linewidth=0.5, hatch="///", alpha=0.84, label="Within-calc. malig. (17M vs 8B)"),
    ]
    ax_lb.legend(handles=leg_b, loc="center left", ncol=1, frameon=False, fontsize=5.5, handlelength=1.1, handletextpad=0.3, labelspacing=0.25)

    ax_b = add_ax(fig, 0.56, 0.86, 2.86, 2.12)
    clean_ax(ax_b, grid_axis="y"); ax_b.axhline(0.50, color=MID, ls="--", lw=0.85, zorder=2); ax_b.axvline(5.5, color=INK, ls="--", lw=0.85, zorder=4)
    xs_b, bw_b = np.arange(len(m8), dtype=float), 0.34
    trk_v, trk_lo, trk_hi, trk_p, wth_v, wth_lo, wth_hi, cols_m8 = [], [], [], [], [], [], [], []
    for mk, _ in m8:
        r = calc_by[mk]
        tv, tlo, thi = float(r["track_flag_auroc_clean250"]), float(r["track_flag_ci_lo_clean250"]), float(r["track_flag_ci_hi_clean250"])
        wv, wlo, whi = float(r["within_calc_malig_auroc"]), float(r["within_calc_malig_ci_lo"]), float(r["within_calc_malig_ci_hi"])
        trk_v.append(tv); trk_lo.append(max(0.0, tv - tlo)); trk_hi.append(max(0.0, thi - tv)); trk_p.append(float(r["track_spearman_p_clean250"]))
        wth_v.append(wv); wth_lo.append(max(0.0, wv - wlo)); wth_hi.append(max(0.0, whi - wv)); cols_m8.append(MODEL_COL[mk])
    draw_chance_bars(ax_b, xs_b - bw_b / 2.0, trk_v, width=bw_b, color=cols_m8, yerr=[trk_lo, trk_hi], baseline=0.50, edgecolor="white", lw=0.5, alpha=0.92, zorder=3, cap_size=1.0)
    draw_chance_bars(ax_b, xs_b + bw_b / 2.0, wth_v, width=bw_b, color=cols_m8, yerr=[wth_lo, wth_hi], baseline=0.50, edgecolor="white", lw=0.5, hatch="///", alpha=0.82, zorder=3, cap_size=1.0)
    for xi, tv, thi_e, pv, col in zip(xs_b, trk_v, trk_hi, trk_p, cols_m8):
        if pv < 0.05:
            ax_b.text(xi - bw_b / 2.0, tv + thi_e + 0.015, "*", fontsize=6.5, fontweight="bold", color=col, ha="center", va="bottom", zorder=5)
    ax_b.text(6.5, 1.02, "ROI", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=SUB_INK)
    ax_b.set_xlim(-0.58, len(m8) - 0.42); ax_b.set_ylim(0.30, 1.06); ax_b.set_yticks([0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax_b.set_xticks(xs_b); ax_b.set_xticklabels([lbl for _, lbl in m8], fontsize=5.5, fontweight="bold", rotation=42, ha="right", rotation_mode="anchor")
    ax_b.set_ylabel("AUROC (95% CI)", fontsize=5.8, fontweight="bold")

    add_panel_header(fig, 3.66, 3.44, H, "c", "Engineering & same-scaling controls across 4 cohorts")
    ax_lc = add_ax(fig, 3.56, 2.98, 3.50, 0.42); ax_lc.axis("off")
    ctrl_models = [
        ("effnetb0_frozen", "Eff-Lbox", "#009E73", None), ("effnetb0_direct_stretch", "Eff-Stretch", "#52BE80", None),
        ("effnetb0_whole_384", "Eff-384", "#0B5345", None), ("effnetb0_bbox_roi20", "Eff-ROI+20%*", "#117A65", "///"),
        ("usfm_lora", "USFM-Stretch", "#E69F00", None), ("usfm_lora_bbox_roi20", "USFM-ROI+20%*", "#B9770E", "///"),
    ]
    leg_c = [Patch(facecolor=col_c, edgecolor="white", linewidth=0.5, hatch=ht, alpha=0.92, label=lbl) for _, lbl, col_c, ht in ctrl_models]
    ax_lc.legend(handles=leg_c, loc="center left", ncol=3, frameon=False, fontsize=5.5, handlelength=1.35, handleheight=1.05, handletextpad=0.28, columnspacing=0.90, labelspacing=0.25)

    cohs_c = [("BrEaST", "BrEaST\n(252)"), ("BUSI-WHU", "BUSI-WHU\n(816)"), ("BUSI_Cairo_dedup497", "BUSI Cairo\n(497)"), ("BUS_UCLM_2025", "BUS-UCLM*\n(36p/41u)")]
    ax_c = add_ax(fig, 4.02, 0.86, 2.98, 2.04)
    clean_ax(ax_c, grid_axis="y"); ax_c.axvspan(2.5, 3.5, color="#F3F5F8", zorder=0); ax_c.axhline(0.50, color=MID, ls="--", lw=0.85, zorder=2)
    xs_c, bw_c = np.arange(len(cohs_c), dtype=float), 0.13
    offs_c = (np.arange(len(ctrl_models)) - (len(ctrl_models) - 1) / 2.0) * bw_c
    for (mk, _, col_c, ht), dx in zip(ctrl_models, offs_c):
        vals_c = [auc_map[(ck, mk)]["auroc"] for ck, _ in cohs_c]
        lo_c = [max(0.0, auc_map[(ck, mk)]["auroc"] - auc_map[(ck, mk)]["ci_lo"]) for ck, _ in cohs_c]
        hi_c = [max(0.0, auc_map[(ck, mk)]["ci_hi"] - auc_map[(ck, mk)]["auroc"]) for ck, _ in cohs_c]
        draw_chance_bars(ax_c, xs_c + dx, vals_c, width=bw_c, color=col_c, yerr=[lo_c, hi_c], baseline=0.50, edgecolor="white", lw=0.45, hatch=ht, alpha=0.92, zorder=3, cap_size=0.85)
    ax_c.plot([-0.42, 0.42], [ord_br, ord_br], color=INK, ls="--", lw=1.0, zorder=5)
    ax_c.text(0.0, ord_br + 0.012, f"Ord. {ord_br:.3f}", fontsize=5.5, fontweight="bold", color=INK, ha="center", va="bottom", zorder=6)
    ax_c.set_xlim(-0.52, len(cohs_c) - 0.48); ax_c.set_ylim(0.50, 1.04); ax_c.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax_c.set_xticks(xs_c); ax_c.set_xticklabels([cl for _, cl in cohs_c], fontsize=5.5, fontweight="bold")
    ax_c.set_ylabel("External AUROC (95% CI)", fontsize=5.8, fontweight="bold")
    fig.text(3.66 / W2, 0.18 / H, "*BBox-ROI (+20%) requires reference lesion masks; BUS-UCLM uses 36-pt cluster 95% CIs.", fontsize=5.5, style="italic", color=SUB_INK, ha="left", va="bottom")

    save_v32_figure(fig, "Fig5_dual_operating_points_and_roi")


def build_fig6(bundle: dict) -> None:
    recal_n50_s = [r for r in bundle["v32_local_recal_n50_audit"] if r["sampling"] == "stratified"]
    recal_by = {(r["cohort"], r["model_key"]): r for r in recal_n50_s}
    recal_agg = pd.DataFrame(bundle["v32_local_recal_aggregate"])
    meta_r = bundle["v32_local_recal_meta"]
    dca_grid = pd.DataFrame(bundle["v32_birads4_dca_grid_temp_platt"])
    dca_2pct = {(r["calibration"], r["model_key"]): r for r in bundle["v32_birads4_dca_2pct_audit"]}
    down_by = {(r["model_key"], r["rule"]): r for r in bundle["v32_birads4_downgrade_dual_denom"]}
    p6 = bundle["primary_6"]

    H = 7.95
    fig = init_fig(H)

    n_sw = int(meta_r["n50_stratified_majority_wins"])
    n_uw = int(meta_r["n50_unstratified_majority_wins"])
    add_panel_header(fig, 0.24, 7.64, H, "a", f"Paired ΔICI at n = 50 (stratified: {n_sw}/18 maj. wins; random: {n_uw}/18)")

    def _coh_imp(ck):
        return sum(1 for mk, _ in p6 if float(recal_by[(ck, mk)]["local_win_fraction"]) > 0.5)

    cohs_a = [
        ("BrEaST", f"BrEaST\n({_coh_imp('BrEaST')}/6 imp.)"),
        ("BUSI-WHU", f"BUSI-WHU\n({_coh_imp('BUSI-WHU')}/6 imp.)"),
        ("BUSI_Cairo_dedup497", f"BUSI Cairo\n({_coh_imp('BUSI_Cairo_dedup497')}/6 imp.)"),
    ]
    mat_a = np.zeros((len(p6), len(cohs_a)), dtype=float)
    lbl_a, hl_a = [], np.zeros_like(mat_a, dtype=bool)
    for ri, (mk, _) in enumerate(p6):
        row_l = []
        for ci, (ckey, _) in enumerate(cohs_a):
            r = recal_by[(ckey, mk)]
            med, win = float(r["paired_delta_ICI_median"]), float(r["local_win_fraction"])
            mat_a[ri, ci] = med
            hl_a[ri, ci] = bool(med > 0.0)
            row_l.append(f"{fmt_minus(med, 3, True)}\n({100.0 * win:.0f}% win)")
        lbl_a.append(row_l)

    ax_a = add_ax(fig, 0.90, 5.06, 2.84, 1.98)
    norm_a = TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.16)
    draw_annotated_heatmap(ax_a, values=mat_a, labels=lbl_a, row_labels=[MODEL_SHORT[mk] for mk, _ in p6], col_labels=[cl for _, cl in cohs_a], cmap=plt.cm.RdBu_r, norm=norm_a, highlight_mask=hl_a, highlight_color=CRIMSON, highlight_lw=1.35, cell_fs=5.5, xtick_top=True)

    ax_cb_a = add_ax(fig, 0.90, 4.70, 2.84, 0.11)
    sm_a = plt.cm.ScalarMappable(cmap=plt.cm.RdBu_r, norm=norm_a)
    sm_a.set_array([])
    cb_a = fig.colorbar(sm_a, cax=ax_cb_a, orientation="horizontal")
    cb_a.set_ticks([-0.15, -0.08, 0.0, 0.08, 0.15]); cb_a.set_ticklabels(["−0.15", "−0.08", "0", "+0.08", "+0.15"])
    cb_a.ax.tick_params(labelsize=5.5, length=2.0, width=0.55, color=INK, pad=1.5)
    cb_a.outline.set_linewidth(0.55); cb_a.outline.set_edgecolor(INK)
    cb_a.set_label("Median ΔICI (Local − Dev Platt; <0 blue = improved)\nstratified assumes known site case mix; crimson: ΔICI > 0", fontsize=5.5, fontweight="bold", color=INK, labelpad=2.0)

    add_panel_header(fig, 4.14, 7.64, H, "b", "Recalibration sampling: stratified vs random")
    ax_lb = add_ax(fig, 4.14, 7.20, 2.94, 0.34); ax_lb.axis("off")
    cohs_b = [("BrEaST", "BrEaST", [20, 30, 50, 75, 100]), ("BUSI-WHU", "BUSI-WHU", [20, 30, 50, 75, 100, 150]), ("BUSI_Cairo_dedup497", "BUSI Cairo", [20, 30, 50, 75, 100, 150])]
    xb0, wb, gb = 4.28, 0.84, 0.12
    for ci, (ckey, clbl, ngrid) in enumerate(cohs_b):
        ax_bi = add_ax(fig, xb0 + ci * (wb + gb), 4.78, wb, 2.18)
        clean_ax(ax_bi, grid_axis="y"); ax_bi.axvline(50, color=MID, ls=":", lw=0.85, zorder=1)
        s_sub = recal_agg[(recal_agg["cohort"] == ckey) & (recal_agg["sampling"] == "stratified")].sort_values("n_cal")
        u_sub = recal_agg[(recal_agg["cohort"] == ckey) & (recal_agg["sampling"] == "unstratified")].sort_values("n_cal")
        ax_bi.plot(s_sub["n_cal"], s_sub["six_model_mean_of_DevLocked_Platt_ICI_median"], color=INK, ls="--", lw=1.1, zorder=2.5)
        ax_bi.plot(s_sub["n_cal"], s_sub["six_model_mean_of_Local_Platt_2DOF_ICI_median"], color="#D55E00", ls="-", lw=1.45, marker="o", ms=3.5, mec="white", mew=0.35, zorder=4)
        ax_bi.plot(u_sub["n_cal"], u_sub["six_model_mean_of_Local_Platt_2DOF_ICI_median"], color=DEEP_BLUE, ls="-.", lw=1.35, marker="^", mfc="white", mec=DEEP_BLUE, mew=0.95, ms=3.7, zorder=3.5)
        v50_s = float(s_sub[s_sub["n_cal"] == 50]["six_model_mean_of_Local_Platt_2DOF_ICI_median"].iloc[0])
        v50_u = float(u_sub[u_sub["n_cal"] == 50]["six_model_mean_of_Local_Platt_2DOF_ICI_median"].iloc[0])
        halo_kw = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88)
        x_s_lbl = 54 if max(ngrid) <= 100 else 57
        y_s_off = 0.017 if ckey in ("BrEaST", "BUSI_Cairo_dedup497") else 0.011
        ax_bi.text(x_s_lbl, v50_s - y_s_off, f"{v50_s:.3f}", fontsize=5.5, fontweight="bold", color="#D55E00", ha="left", va="top", bbox=halo_kw, zorder=5)
        ax_bi.text(x_s_lbl, v50_u + 0.005, f"{v50_u:.3f}", fontsize=5.5, fontweight="bold", color=DEEP_BLUE, ha="left", va="bottom", bbox=halo_kw, zorder=5)
        ax_bi.set_ylim(0.018, 0.152); ax_bi.set_xlim(10, max(ngrid) + 12)
        xt = [20, 50, 100] + ([150] if 150 in ngrid else [])
        ax_bi.set_xticks(xt); ax_bi.set_xticklabels([str(x) for x in xt], fontsize=5.5)
        ax_bi.set_title(clbl, fontsize=5.6, fontweight="bold", color=INK, pad=2.5)
        if ci == 0:
            ax_bi.set_ylabel("Mean 6-model ICI", fontsize=5.8, fontweight="bold")
        else:
            ax_bi.set_yticklabels([])
        if ci == 1:
            ax_bi.set_xlabel("Local calibration n", fontsize=5.75, fontweight="bold")

    leg_b = [
        Line2D([0], [0], color=INK, ls="--", lw=1.1, label="Dev Platt ref."),
        Line2D([0], [0], color="#D55E00", ls="-", lw=1.4, marker="o", ms=3.6, label="Stratified"),
        Line2D([0], [0], color=DEEP_BLUE, ls="-.", lw=1.35, marker="^", mfc="white", mec=DEEP_BLUE, mew=0.9, ms=3.7, label="Random"),
    ]
    ax_lb.legend(handles=leg_b, loc="center", ncol=3, frameon=False, fontsize=5.5, handlelength=1.2, handletextpad=0.28, columnspacing=0.95)

    add_panel_header(fig, 0.24, 3.92, H, "c", "Incremental BI-RADS 4 DCA (ΔNB vs biopsy all; 0–20%)")
    ax_lc = add_ax(fig, 0.34, 3.48, 3.52, 0.38); ax_lc.axis("off")
    leg_c = []
    for ci, (cal_key, cal_title, x_dca) in enumerate([("Temperature", "Dev-locked Temperature", 0.56), ("Platt", "Dev-locked Platt", 2.26)]):
        ax_ci = add_ax(fig, x_dca, 0.64, 1.54, 2.56)
        clean_ax(ax_ci, grid_axis="both"); ax_ci.axhline(0.0, color=INK, ls="-", lw=0.85, zorder=2); ax_ci.axvline(2.0, color=CRIMSON, ls="--", lw=1.0, zorder=5)
        sub_c = dca_grid[dca_grid["calibration"] == cal_key]
        for mk, _ in p6:
            sm = sub_c[sub_c["model_key"] == mk].sort_values("threshold")
            tx, dy, lo, hi = sm["threshold"].to_numpy(float) * 100.0, sm["delta_nb_vs_biopsy_all"].to_numpy(float), sm["delta_nb_ci_lo"].to_numpy(float), sm["delta_nb_ci_hi"].to_numpy(float)
            col = MODEL_COL[mk]; ls = "--" if mk.endswith("_lp") else "-"; lw = 1.45 if mk == "usfmae_lora" else 1.1
            ax_ci.plot(tx, dy, color=col, ls=ls, lw=lw, zorder=4)
            if mk == "usfmae_lora":
                ax_ci.fill_between(tx, lo, hi, color=col, alpha=0.16, zorder=1.5)
            elif mk == "usfm_lora":
                ax_ci.fill_between(tx, lo, hi, color=col, alpha=0.10, zorder=1.2)
            if ci == 0:
                leg_c.append(Line2D([0], [0], color=col, ls=ls, lw=lw, label=MODEL_SHORT[mk]))
        mae2 = dca_2pct[(cal_key, "usfmae_lora")]
        dnb2, sp2, ms2 = float(mae2["delta_nb_vs_biopsy_all"]), int(mae2["benign_spared"]), int(mae2["malignant_missed"])
        dnb_str = f"+{dnb2:.6f}" if dnb2 > 0 else f"{dnb2:.5f}".replace("-", "−")
        ax_ci.text(2.6, 0.044, "BI-RADS 3\n≤2% ref.", fontsize=5.5, fontweight="bold", color=CRIMSON, ha="left", va="top", bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85), zorder=6)
        ax_ci.text(19.8, -0.143, f"@2% MAE-LoRA: {dnb_str}\n({sp2} spared / {ms2} missed)", fontsize=5.5, fontweight="bold", color=MODEL_COL["usfmae_lora"], ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=RULE_GRAY, lw=0.6, alpha=0.95), zorder=6)
        ax_ci.set_xlim(0.0, 20.5); ax_ci.set_ylim(-0.148, 0.050)
        ax_ci.set_xticks([0, 2, 5, 10, 15, 20]); ax_ci.set_xticklabels(["0", "2", "5", "10", "15", "20"], fontsize=5.5)
        ax_ci.set_yticks([-0.14, -0.10, -0.05, 0.0, 0.04]); ax_ci.set_yticklabels(["−0.14", "−0.10", "−0.05", "0", "+0.04"], fontsize=5.5)
        ax_ci.set_title(cal_title, fontsize=5.75, fontweight="bold", color=INK, pad=2.8)
        ax_ci.set_xlabel("Threshold probability (%)", fontsize=5.7, fontweight="bold")
        if ci == 0:
            ax_ci.set_ylabel("ΔNB (Model − Biopsy all)", fontsize=5.8, fontweight="bold")
        else:
            ax_ci.set_yticklabels([])
    ax_lc.legend(handles=leg_c, loc="center", ncol=3, frameon=False, fontsize=5.5, handlelength=1.2, handletextpad=0.28, columnspacing=1.05, labelspacing=0.2)

    add_panel_header(fig, 4.14, 3.92, H, "d", "Exploratory BI-RADS 4 downgrade (95%-sens. cutoff)")
    ax_ld = add_ax(fig, 4.14, 3.52, 2.94, 0.30); ax_ld.axis("off")
    leg_d = [
        Patch(facecolor=SLATE_HDR, edgecolor="white", linewidth=0.5, alpha=0.92, label="R1: all BI-4 (solid)"),
        Patch(facecolor=SLATE_HDR, edgecolor="white", linewidth=0.5, hatch="///", alpha=0.84, label="R2: 4a only (hatched)"),
    ]
    ax_ld.legend(handles=leg_d, loc="center left", ncol=2, frameon=False, fontsize=5.5, handlelength=1.1, handletextpad=0.3, columnspacing=0.8)

    ax_d = add_ax(fig, 4.54, 0.72, 2.46, 2.66)
    clean_ax(ax_d, grid_axis="y"); ax_d.axhline(2.0, color=CRIMSON, ls="--", lw=0.95, zorder=2)
    ax_d.text(5.46, 2.8, "≤2%", fontsize=5.5, fontweight="bold", color=CRIMSON, va="bottom", ha="left", zorder=5)
    xs_d, bw_d = np.arange(len(p6), dtype=float), 0.35
    p1_vals, lo1_errs, hi1_errs, r1_lbls = [], [], [], []
    p2_vals, lo2_errs, hi2_errs, r2_lbls, r2_miss0, cols_d = [], [], [], [], [], []
    for mk, _ in p6:
        r1 = down_by[(mk, "R1_unconstrained_BI4")]
        r2 = down_by[(mk, "R2_4a_constrained")]
        p1, lo1, hi1 = 100.0 * float(r1["denom1_missed_over_downgraded_n"]), 100.0 * float(r1["denom1_ci95_lo"]), 100.0 * float(r1["denom1_ci95_hi"])
        p2, lo2, hi2 = 100.0 * float(r2["denom1_missed_over_downgraded_n"]), 100.0 * float(r2["denom1_ci95_lo"]), 100.0 * float(r2["denom1_ci95_hi"])
        p1_vals.append(p1); lo1_errs.append(max(0.0, p1 - lo1)); hi1_errs.append(max(0.0, hi1 - p1)); r1_lbls.append(f"{r1['denom1_label']} ({int(r1['cancers_missed'])}/58)")
        p2_vals.append(p2); lo2_errs.append(max(0.0, p2 - lo2)); hi2_errs.append(max(0.0, hi2 - p2)); r2_lbls.append(f"{r2['denom1_label']} ({int(r2['cancers_missed'])}/58)")
        r2_miss0.append(int(r2["cancers_missed"]) == 0); cols_d.append(MODEL_COL[mk])
    draw_chance_bars(ax_d, xs_d - bw_d / 2.0, p1_vals, width=bw_d, color=cols_d, yerr=[lo1_errs, hi1_errs], baseline=0.0, edgecolor="white", lw=0.5, alpha=0.92, zorder=3, cap_size=1.1)
    draw_chance_bars(ax_d, xs_d + bw_d / 2.0, p2_vals, width=bw_d, color=cols_d, yerr=[lo2_errs, hi2_errs], baseline=0.0, edgecolor="white", lw=0.5, hatch="///", alpha=0.82, zorder=3, cap_size=1.1)
    for xi, p1, hi1e, l1, p2, hi2e, l2, m0 in zip(xs_d, p1_vals, hi1_errs, r1_lbls, p2_vals, hi2_errs, r2_lbls, r2_miss0):
        ax_d.text(xi - bw_d / 2.0, p1 + hi1e + 1.8, l1, fontsize=5.5, color=INK, ha="center", va="bottom", rotation=90, zorder=5)
        ax_d.text(xi + bw_d / 2.0, p2 + hi2e + 1.8, l2, fontsize=5.5, color=(CRIMSON if m0 else SUB_INK), fontweight=("bold" if m0 else "normal"), ha="center", va="bottom", rotation=90, zorder=5)
    ax_d.set_xlim(-0.55, 6.05); ax_d.set_ylim(0.0, 99.0); ax_d.set_yticks([0, 20, 40, 60, 80])
    ax_d.set_xticks(xs_d); ax_d.set_xticklabels([MODEL_SHORT[mk] for mk, _ in p6], fontsize=5.5, fontweight="bold", rotation=32, ha="right", rotation_mode="anchor")
    ax_d.set_ylabel("Downgraded cancer % (95% CI)", fontsize=5.8, fontweight="bold")

    save_v32_figure(fig, "Fig6_model_calibration_and_incremental_dca")
