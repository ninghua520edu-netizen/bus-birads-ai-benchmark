"""Supplementary Figures S1–S2 for Paper 1 v3.2_npjdm.
  - Fig. S1: FigS1_authentic_breast_median_cases (R1-M4 target-derived cutoff wording)
  - Fig. S2: FigS2_multisource_aggregation_matrix (AUD-05 / R1-M3: removes inferential
             significance P-values on descriptive Spain BUS-UCLM column)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from PIL import Image
from scipy.special import expit

from v32_plot_common import (
    CRIMSON,
    INK,
    MID,
    MODEL_COL,
    MODEL_SHORT,
    RULE_GRAY,
    SUB_INK,
    W2,
    add_ax,
    add_panel_header,
    clean_ax,
    draw_chance_bars,
    fmt_minus,
    init_fig,
    save_v32_figure,
    show_ultrasound_with_mask,
)


def build_figS1(bundle: dict) -> None:
    sc = bundle["selected_authentic_cases_v32"]
    case_by_role = {c["case_role"]: c for c in sc["cases"]}
    thr_iso = sc["iso88_thresholds_logit"]
    thr_ydn = sc["youden_thresholds_logit"]

    roles = [
        ("Case1_Missed_Small_or_DCIS", "Missed <10 mm / broad-DCIS union"),
        ("Case2_Missed_Explicit_Calcified", "Missed explicit-calcification pool"),
        ("Case3_Benign_Mimic_FP", "Benign false-positive pool"),
    ]
    bar_keys = [
        "resnet50_frozen", "effnetb0_frozen", "usfm_lp", "usfm_lora",
        "usfmae_lp", "usfmae_lora", "effnetb0_roi20", "usfm_lora_roi20",
    ]

    H = 6.95
    fig = init_fig(H)
    row_h = 2.08
    y_tops = [6.76, 4.54, 2.32]
    tags = ["a", "b", "c"]
    for (role, pool_title), y_top, tag in zip(roles, y_tops, tags):
        c = case_by_role[role]
        y0 = y_top - row_h
        lab = "Malignant" if int(c["label"]) == 1 else "Benign"
        n_iso = sum(int(c["pred_iso88_8models"][k]) for k in bar_keys[:6])
        n_ydn = sum(int(c["pred_youden_8models"][k]) for k in bar_keys[:6])
        verb = "flagged" if int(c["label"]) == 1 else "false-positive"

        fig.text(0.14 / W2, (y_top - 0.04) / H, tag, fontsize=8.8, fontweight="bold", color=INK, va="top", ha="left")
        frame_x, frame_y, frame_w, frame_h = 0.34, y0 + 0.06, 2.08, row_h - 0.12
        ax_bg = add_ax(fig, frame_x, frame_y, frame_w, frame_h)
        ax_bg.set_facecolor("#11161C"); ax_bg.set_xticks([]); ax_bg.set_yticks([])
        for sp in ax_bg.spines.values():
            sp.set_edgecolor("#4A525A"); sp.set_linewidth(0.75)

        img = np.asarray(Image.open(c["image_path"]).convert("RGB"))
        ih, iw = img.shape[:2]
        scale = min(frame_w / iw, frame_h / ih)
        sub_w, sub_h = iw * scale, ih * scale
        ax_img = add_ax(fig, frame_x + (frame_w - sub_w) / 2.0, frame_y + (frame_h - sub_h) / 2.0, sub_w, sub_h)
        show_ultrasound_with_mask(ax_img, img, c["mask_path"], show_contour=True, contour_lw=0.95)
        for sp in ax_img.spines.values():
            sp.set_visible(False)

        ax_t = add_ax(fig, 2.54, y0 + 0.06, 1.90, row_h - 0.12)
        ax_t.set_xlim(0, 1); ax_t.set_ylim(0, 1); ax_t.axis("off")
        ax_t.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.01,rounding_size=0.03", fc="#F8FAFC", ec=RULE_GRAY, lw=0.7))
        lines = [
            (f"Case {c['CaseID']} · {lab}", 6.3, "bold", CRIMSON if lab == "Malignant" else "#2166AC"),
            (f"{c['Diagnosis']}", 5.6, "bold", INK),
            (f"BI-RADS {c['BIRADS']} · {c['max_diam_mm']:.1f} mm", 5.6, "normal", INK),
            (f"Calcifications: {c['Calcifications']}", 5.6, "normal", INK),
            (f"Pool: {pool_title}", 5.5, "normal", SUB_INK),
            (f"Pool n = {c['pool_size']}; upper-med rank {c['selected_rank_0based']}", 5.5, "normal", SUB_INK),
            (f"Mean primary-6 prob = {c['mean_prob_primary6']:.3f}", 5.5, "normal", SUB_INK),
            (f"Primary-6 {verb}: Youden {n_ydn}/6 · 88.3% {n_iso}/6", 5.5, "bold", INK),
        ]
        yy = 0.90
        for txt, fs, fw, colr in lines:
            ax_t.text(0.06, yy, txt, fontsize=fs, fontweight=fw, color=colr, va="top", ha="left", wrap=True)
            yy -= 0.112 if fs < 6 else 0.13

        ax_b = add_ax(fig, 5.38, y0 + 0.32, 1.64, row_h - 0.44)
        clean_ax(ax_b, grid_axis="x")
        ys_bar = np.arange(len(bar_keys))[::-1].astype(float)
        for yi, k in zip(ys_bar, bar_keys):
            p_val = float(expit(float(c["logits_8models"][k])))
            t_y, t_i = float(expit(float(thr_ydn[k]))), float(expit(float(thr_iso[k])))
            ax_b.barh(yi, p_val, height=0.56, color=MODEL_COL[k], alpha=0.88, zorder=3)
            ax_b.plot([t_y, t_y], [yi - 0.32, yi + 0.30], color=INK, lw=1.25, zorder=5)
            ax_b.plot([t_i], [yi + 0.34], marker="v", color=CRIMSON, ms=3.5, mec="white", mew=0.35, zorder=7, ls="none")
        ax_b.axhline(1.5, color="#8C959F", ls=":", lw=0.85, zorder=2)
        ax_b.set_xlim(0.0, 1.05); ax_b.set_ylim(-0.55, len(bar_keys) - 0.35)
        ax_b.set_yticks(ys_bar); ax_b.set_yticklabels([MODEL_SHORT[k] for k in bar_keys], fontsize=5.5, fontweight="bold")
        ax_b.tick_params(axis="y", length=0); ax_b.spines["left"].set_visible(False)
        ax_b.set_xticks([0.0, 0.5, 1.0]); ax_b.set_xticklabels(["0", "0.5", "1.0"], fontsize=5.5)
        ax_b.set_xlabel("Malignancy probability", fontsize=5.6, color=SUB_INK)

    ax_leg = add_ax(fig, 0.30, 0.14, 6.60, 0.14); ax_leg.axis("off")
    leg = [
        Line2D([0], [0], color="#FFD166", ls="--", lw=1.1, label="Reference lesion contour"),
        Line2D([0], [0], color=INK, marker="|", ls="none", ms=7.0, mew=1.35, label="Source OOF Youden cutoff"),
        Line2D([0], [0], marker="v", color="none", mfc=CRIMSON, mec="white", ms=4.2, label="Target-derived 88.3% spec. cutoff"),
    ]
    ax_leg.legend(handles=leg, loc="center", ncol=3, frameon=False, fontsize=5.5, handletextpad=0.35, columnspacing=1.25)

    save_v32_figure(fig, "FigS1_authentic_breast_median_cases")


def build_figS2(bundle: dict) -> None:
    ms_df = pd.DataFrame(bundle["multisource_external_only"])
    ms_lookup = {(r["arch"], r["arm"], r["eval_cohort"]): r for _, r in ms_df.iterrows()}
    did_rows = {r["model_key"]: r for r in bundle["dataset_id_pure_public_3coh"]}

    H = 4.44
    fig = init_fig(H)
    add_panel_header(fig, 0.30, 4.12, H, "a", "External-only multi-source ΔAUROC vs single-source S0 (in-distribution masked)")
    ax_a = add_ax(fig, 1.02, 0.96, 3.10, 2.70)

    ms_rows = [
        ("EfficientNet-B0", "A1", "EffNet A1"), ("EfficientNet-B0", "A2", "EffNet A2"), ("EfficientNet-B0", "B", "EffNet B"),
        ("USFM-LoRA", "A1", "USFM A1"), ("USFM-LoRA", "A2", "USFM A2"), ("USFM-LoRA", "B", "USFM B"),
        ("USF-MAE-LoRA", "A1", "MAE A1"), ("USF-MAE-LoRA", "A2", "MAE A2"), ("USF-MAE-LoRA", "B", "MAE B"),
    ]
    ms_cols = [
        ("BrEaST", "BrEaST\n(252)"), ("BUSI-WHU", "BUSI-WHU\n(816)"),
        ("BUSI_Cairo_dedup497", "BUSI Cairo\n(497)"), ("BUS_UCLM_2025", "BUS-UCLM*\n(36p/41u)"),
    ]
    ax_a.set_xlim(-0.5, len(ms_cols) - 0.5); ax_a.set_ylim(-0.5, len(ms_rows) - 0.5); ax_a.invert_yaxis()
    cmap_div = plt.cm.RdBu
    norm_div = TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.10)

    for ri, (arch, arm, _) in enumerate(ms_rows):
        for ci, (ck, _) in enumerate(ms_cols):
            rec = ms_lookup[(arch, arm, ck)]
            if str(rec["status"]) == "IN_DISTRIBUTION_MASKED":
                ax_a.add_patch(Rectangle((ci - 0.48, ri - 0.46), 0.96, 0.92, facecolor="#E5E8EC", edgecolor="#B0B8C0", hatch="////", lw=0.5, zorder=2))
                ax_a.text(ci, ri, "In-dist", ha="center", va="center", fontsize=5.5, fontweight="bold", color=SUB_INK, bbox=dict(boxstyle="round,pad=0.14", fc="#EAECEF", ec="none"), zorder=3)
                continue
            dv = float(rec["delta_vs_s0"])
            pv_raw = rec["p_delong_vs_s0"]
            pv = None if (pv_raw is None or (isinstance(pv_raw, float) and np.isnan(pv_raw))) else float(pv_raw)
            fc = cmap_div(norm_div(np.clip(dv, -0.10, 0.10)))
            highlight = (arch == "USF-MAE-LoRA" and arm in ("A2", "B") and ck == "BUSI_Cairo_dedup497")
            ax_a.add_patch(Rectangle((ci - 0.48, ri - 0.46), 0.96, 0.92, facecolor=fc, edgecolor=INK if highlight else "white", lw=1.3 if highlight else 0.6, zorder=2 if not highlight else 3.5))
            tc = "white" if abs(dv) >= 0.062 else INK
            dv_str = "0.000" if abs(dv) < 0.0005 else fmt_minus(dv, 3, True)
            # Strictly suppress inferential P values on descriptive BUS-UCLM (AUD-05 / R1-M3)
            if pv is not None and pv < 0.05 and ck != "BUS_UCLM_2025":
                ptxt = f"P={pv:.4f}" if pv < 0.001 else f"P={pv:.3f}"
                ax_a.text(ci, ri - 0.13, dv_str, ha="center", va="center", fontsize=5.6, fontweight="bold", color=tc, zorder=4)
                ax_a.text(ci, ri + 0.20, ptxt, ha="center", va="center", fontsize=5.5, fontweight="bold", color=tc, zorder=4)
            else:
                ax_a.text(ci, ri, dv_str, ha="center", va="center", fontsize=5.6, color=tc, zorder=4)

    for y_div in (2.5, 5.5):
        ax_a.axhline(y_div, color=INK, lw=0.85, zorder=5)
    ax_a.set_yticks(np.arange(len(ms_rows))); ax_a.set_yticklabels([x[2] for x in ms_rows], fontsize=5.7, fontweight="bold")
    ax_a.set_xticks(np.arange(len(ms_cols))); ax_a.set_xticklabels([x[1] for x in ms_cols], fontsize=5.6, fontweight="bold")
    ax_a.xaxis.tick_top(); ax_a.tick_params(length=0)
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    ax_cb = add_ax(fig, 1.30, 0.56, 2.54, 0.09)
    sm = plt.cm.ScalarMappable(cmap=cmap_div, norm=norm_div)
    cb = fig.colorbar(sm, cax=ax_cb, orientation="horizontal")
    cb.set_ticks([-0.10, -0.05, 0.0, 0.05, 0.10]); cb.set_ticklabels(["−0.10", "−0.05", "0", "+0.05", "+0.10"])
    cb.ax.tick_params(labelsize=5.5, length=2.0, width=0.5); cb.outline.set_linewidth(0.5)
    fig.text(2.57 / W2, 0.22 / H, "ΔAUROC (multi-source − S0; bold box = USF-MAE A2 & B on Cairo; *BUS-UCLM descriptive, no P tests)", fontsize=5.5, color=SUB_INK, ha="center", va="bottom")

    add_panel_header(fig, 4.55, 4.12, H, "b", "Tight-ROI Dataset-ID vs malignancy (9 encoders)")
    ax_b = add_ax(fig, 4.68, 0.88, 2.36, 2.66)
    clean_ax(ax_b, grid_axis="y"); ax_b.spines["bottom"].set_visible(False)
    ms_keys = [
        ("ms_effnet_A1", "Eff A1"), ("ms_effnet_A2", "Eff A2"), ("ms_effnet_B", "Eff B"),
        ("ms_usfm_lora_A1", "USFM A1"), ("ms_usfm_lora_A2", "USFM A2"), ("ms_usfm_lora_B", "USFM B"),
        ("ms_usfmae_lora_A1", "MAE A1"), ("ms_usfmae_lora_A2", "MAE A2"), ("ms_usfmae_lora_B", "MAE B"),
    ]
    xs_b = np.arange(len(ms_keys), dtype=float)
    roi_vals = [float(did_rows[mk]["roi_dataset_id_macro_auroc"]) for mk, _ in ms_keys]
    mal_vals = [float(did_rows[mk]["roi_mean_within_mal_auroc"]) for mk, _ in ms_keys]
    bw = 0.34
    draw_chance_bars(ax_b, xs_b - bw / 2.0, roi_vals, width=bw, color="#0072B2", baseline=0.50, edgecolor="white", lw=0.55, alpha=0.92, zorder=3)
    draw_chance_bars(ax_b, xs_b + bw / 2.0, mal_vals, width=bw, color="#009E73", baseline=0.50, edgecolor="white", lw=0.55, alpha=0.92, zorder=3)
    ax_b.axhline(0.50, color=MID, ls="--", lw=0.9, zorder=4, clip_on=False)
    for x_div in (2.5, 5.5):
        ax_b.axvline(x_div, color=MID, ls=":", lw=0.8, zorder=2)
    for tx, tlbl in ((1.0, "EffNet"), (4.0, "USFM"), (7.0, "USF-MAE")):
        ax_b.text(tx, 1.012, tlbl, fontsize=5.6, fontweight="bold", color=SUB_INK, ha="center", va="bottom")
    ax_b.set_xlim(-0.58, len(ms_keys) - 0.42); ax_b.set_ylim(0.50, 1.05); ax_b.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax_b.set_yticklabels(["0.50", "0.60", "0.70", "0.80", "0.90", "1.00"], fontsize=5.5)
    ax_b.set_ylabel("AUROC", fontsize=5.8, fontweight="bold", color=INK, labelpad=2.0)
    ax_b.set_xticks(xs_b); ax_b.set_xticklabels([lbl for _, lbl in ms_keys], fontsize=5.5, fontweight="bold", rotation=45, ha="right", rotation_mode="anchor")
    ax_b.tick_params(axis="x", length=2.2, pad=2.0)
    leg_b = [
        Patch(facecolor="#0072B2", edgecolor="white", lw=0.5, label="Tight-ROI Data-ID"),
        Patch(facecolor="#009E73", edgecolor="white", lw=0.5, label="Within-Cohort Malig."),
        Line2D([0], [0], color=MID, ls="--", lw=0.9, label="Chance = 0.50"),
    ]
    ax_b.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=5.5, handlelength=1.2, handletextpad=0.35, columnspacing=0.7, labelspacing=0.2)
    fig.text((4.68 + 2.36 / 2.0) / W2, 0.22 / H, f"Tight-ROI ID range {min(roi_vals):.3f}–{max(roi_vals):.3f} (OOS folds)", fontsize=5.5, color=SUB_INK, ha="center", va="bottom")

    save_v32_figure(fig, "FigS2_multisource_aggregation_matrix")
