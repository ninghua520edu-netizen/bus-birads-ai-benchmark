"""Main Figures 1–3 for Paper 1 v3.2_npjdm (Scheme A + Option A unified ResNet-50).
  - Fig. 1: Fig1_five_country_design_and_transfer (R2-m2 Brazil integer distinction)
  - Fig. 2: Fig2_birads_granularity_and_tiebreaking (Option 1: 6-model faceted
            small-multiples Panel c across all 5 analysis sets + R1-m1, R2-m1, R3-m2)
  - Fig. 3: Fig3_cross_cohort_architecture_and_ladder (unified ResNet-50 WHU ROC)
"""
from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from v32_plot_common import (
    CRIMSON,
    DEEP_BLUE,
    GRID_SUBTLE,
    INK,
    MID,
    MODEL_COL,
    MODEL_LABEL,
    MODEL_SHORT,
    MODEL_TEXT_COL,
    RULE_GRAY,
    SLATE_HDR,
    SUB_INK,
    TEAL_OK,
    W2,
    ZEBRA_FILL,
    add_ax,
    add_panel_header,
    clean_ax,
    draw_annotated_heatmap,
    draw_chance_bars,
    fmt_minus,
    fmt_p_compact,
    get_auc_matrix_v32,
    init_fig,
    load_breast_roc_curves,
    load_whu_roc_curves,
    save_v32_figure,
)


def _fmt_sci_p(p: float, digits: int = 2) -> str:
    if p <= 0 or not np.isfinite(p):
        return "NA"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    if round(mant, digits) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.{digits}f} × $10^{{{exp}}}$"


# ==============================================================================
# FIG 1: Five-Country Open Benchmark Design, Provenance & Cross-Cohort Transfer
# ==============================================================================
def build_fig1(bundle: dict) -> None:
    auc_map = get_auc_matrix_v32(bundle)
    clin = bundle["breast_clinical_refs"]

    H = 7.90
    fig = init_fig(H)

    add_panel_header(
        fig, 0.24, 7.60, H, "a",
        "Five-country open benchmark provenance, SSL exposure audit, and unified 5-fold logit ledger",
    )
    ax_s = add_ax(fig, 0.15, 4.56, 6.90, 2.94)
    ax_s.set_xlim(0, 100)
    ax_s.set_ylim(0, 48)
    ax_s.axis("off")

    def card(x, y, w, h, title, body, fc="#F8FAFC", ec="#B8C4D0", title_bg="#262626", body_fs=5.55, hdr_h=4.6):
        ax_s.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.18,rounding_size=0.9", fc=fc, ec=ec, lw=0.75))
        ax_s.add_patch(FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.14,rounding_size=0.7", fc=title_bg, ec="none"))
        ax_s.text(x + w / 2, y + h - hdr_h * 0.50, title, ha="center", va="center", fontsize=5.65, fontweight="bold", color="white")
        ax_s.text(x + w / 2, y + (h - hdr_h) * 0.50, body, ha="center", va="center", fontsize=body_fs, color=INK, linespacing=1.22)

    card(
        0.4, 25.0, 25.8, 22.0,
        "Development (Brazil · BUS-BRA)",
        "INCA (4 scanners; CC BY 4.0)\n1,064 pts · 1,875 imgs (32.1% M)\n5-fold patient-disjoint OOF splits\nThresholds, Temp & Platt locked\nInteger BI-RADS only (dev. cohort)",
        fc="#F2F7FB", ec="#0072B2", title_bg="#0072B2", body_fs=5.55, hdr_h=4.6,
    )
    card(
        0.4, 1.0, 25.8, 22.2,
        "Five-Stage Retrospective Chronology",
        "Stage 1: Initial 4-model BrEaST/WHU eval.\nStage 2: Internal 6-model lock (+USF-MAE)\nStage 3: Pure-public 5-cohort CC BY suite\nStage 4: Post-audit sensitivity & tie-break\nStage 5: Unified 5-fold ledger & repro zip",
        fc="#F6F3FA", ec="#7B4EA3", title_bg="#7B4EA3", body_fs=5.5, hdr_h=4.6,
    )
    card(
        29.8, 1.0, 25.2, 46.0,
        "Models & Contamination Gate",
        "Primary 6 (BUS-BRA single-source):\n• ResNet-50, EfficientNet-B0 (CNN)\n• USFM (BEiT-B/16): LP & LoRA\n• USF-MAE (ViT-B/16): LP & LoRA\n  (all unified to 5-fold mean logit)\n\nPost-hoc Mechanistic Controls:\n• ImageNet-ViT-B/16: LP & LoRA\n• Stretch/Lbox, 384, ROI+20%, MS\n\nSSL Corpus Provenance:\n• ImageNet-1K: 0 US exposure\n• USFM (>2M private): unverifiable\n• USF-MAE: OpenUS-46 audited\n\n64-bit DCT pHash (63 AC bits):\n• 3,947 raw → 3,815 clean imgs\n• 2,670 units; 0 cross-cohort (d ≥ 8)",
        fc="#FFFFFF", ec="#4A525A", title_bg="#262626", body_fs=5.5, hdr_h=4.8,
    )
    card(
        58.6, 36.2, 40.9, 10.8,
        "1. BrEaST (Poland) · Primary BI-RADS Recoding Cohort",
        "256 → 252 lesions (excl. 4 normal); 2 centers / 5 collectors\nSole cohort with recorded 4a–4c · USF-MAE: in OpenUS-46",
        fc="#FFF8F1", ec="#D55E00", title_bg="#D55E00", body_fs=5.5, hdr_h=4.0,
    )
    card(
        58.6, 24.5, 40.9, 10.7,
        "2. BUSI-WHU (China) · External Transfer Context",
        "927 imgs → 816 pts (n = 813 dedup sens.); 2023 v1 → 2025 v3\nNo BI-RADS comparator · Not listed in OpenUS-46",
        fc="#F0FAF6", ec="#009E73", title_bg="#009E73", body_fs=5.5, hdr_h=4.0,
    )
    card(
        58.6, 12.8, 40.9, 10.7,
        "3. BUSI Cairo (Egypt) · Deduplicated External Transfer",
        "629 → 503 clusters → 497 reps (6 disc. excl.; not unique pts)\nNo BI-RADS comparator · USF-MAE SSL exposure unverified",
        fc="#FDF3F7", ec="#CC5588", title_bg="#CC5588", body_fs=5.5, hdr_h=4.0,
    )
    card(
        58.6, 1.0, 40.9, 10.8,
        "4. BUS-UCLM (Spain) · Descriptive External Transfer",
        "38 → 36 pts / 41 units (5 dual-path split; 36-pt cluster CI)\nNo BI-RADS comparator · OpenUS-46 'BUS_UCML' [sic] v1",
        fc="#F4F7FA", ec="#1B4F72", title_bg="#1B4F72", body_fs=5.5, hdr_h=4.0,
    )

    arrow_kw = dict(arrowstyle="-|>,head_length=1.7,head_width=1.15", color="#4A525A", lw=0.80, shrinkA=0, shrinkB=0)
    ax_s.annotate("", xy=(29.1, 36.0), xytext=(26.9, 36.0), arrowprops=arrow_kw)
    ax_s.annotate("", xy=(29.1, 12.1), xytext=(26.9, 12.1), arrowprops=arrow_kw)
    for yc in (41.6, 29.8, 18.1, 6.4):
        ax_s.annotate("", xy=(57.9, yc), xytext=(55.7, yc), arrowprops=arrow_kw)

    # Panel b: 10 x 5 Annotated Cross-Cohort AUROC Heatmap (R2-m2 distinction for BUS-BRA integer grades)
    add_panel_header(
        fig, 0.36, 4.28, H, "b",
        "Cross-cohort discrimination across five open datasets (10 × 5 annotated AUROC heatmap)",
        tag_dx=-0.20,
    )

    cohorts = ["BUS-BRA", "BrEaST", "BUSI-WHU", "BUSI_Cairo_dedup497", "BUS_UCLM_2025"]
    col_labels = [
        "BUS-BRA\n(Dev, n=1,064)",
        "BrEaST\n(Poland, n=252)",
        "BUSI-WHU\n(China, n=816)",
        "BUSI Cairo\n(Egypt, n=497)",
        "BUS-UCLM*\n(Spain, 36p/41u)",
    ]
    row_specs = [
        ("ord_birads", "Recorded BI-RADS (4a–4c)", "clin"),
        ("int_birads", "Collapsed BI-RADS (2–5)", "clin"),
        ("resnet50_frozen", MODEL_LABEL["resnet50_frozen"], "ai"),
        ("effnetb0_frozen", MODEL_LABEL["effnetb0_frozen"], "ai"),
        ("usfm_lp", MODEL_LABEL["usfm_lp"], "ai"),
        ("usfm_lora", MODEL_LABEL["usfm_lora"], "ai"),
        ("usfmae_lp", MODEL_LABEL["usfmae_lp"], "ai"),
        ("usfmae_lora", MODEL_LABEL["usfmae_lora"], "ai"),
        ("imagenet_vit_lp", "ImageNet-ViT-LP (post-hoc)", "ai"),
        ("imagenet_vit_lora", "ImageNet-ViT-LoRA (post-hoc)", "ai"),
    ]

    nrows, ncols = len(row_specs), len(cohorts)
    vals = np.full((nrows, ncols), np.nan, dtype=float)
    labels: list[list[str]] = [["" for _ in range(ncols)] for _ in range(nrows)]
    hl_mask = np.zeros((nrows, ncols), dtype=bool)

    for ri, (mk, _, kind) in enumerate(row_specs):
        for ci, coh in enumerate(cohorts):
            if kind == "clin":
                if coh == "BrEaST":
                    rec = clin[mk]
                    v, lo, hi = float(rec["auroc"]), float(rec["ci_lo"]), float(rec["ci_hi"])
                    vals[ri, ci] = v
                    labels[ri][ci] = f"{v:.3f}\n({lo:.3f}–{hi:.3f})"
                elif coh == "BUS-BRA":
                    vals[ri, ci] = np.nan
                    labels[ri][ci] = "No 4a–4c\n(int. only)" if mk == "ord_birads" else "Int. (dev.)\nnot ext."
                else:
                    vals[ri, ci] = np.nan
                    labels[ri][ci] = "—"
            else:
                rec = auc_map[(coh, mk)]
                v, lo, hi = float(rec["auroc"]), float(rec["ci_lo"]), float(rec["ci_hi"])
                vals[ri, ci] = v
                labels[ri][ci] = f"{v:.3f}\n({lo:.3f}–{hi:.3f})"

    for ci in range(1, ncols):
        best_ri = 2 + int(np.nanargmax(vals[2:, ci]))
        hl_mask[best_ri, ci] = True

    ax_b = add_ax(fig, 1.76, 0.82, 5.26, 3.04)
    cmap = plt.cm.YlGnBu
    norm = Normalize(vmin=0.55, vmax=0.96)
    draw_annotated_heatmap(
        ax_b, vals, labels,
        row_labels=[r[1] for r in row_specs], col_labels=col_labels,
        cmap=cmap, norm=norm, highlight_mask=hl_mask, highlight_color=INK, highlight_lw=1.35,
        cell_fs=5.5, na_text="—", row_dividers=[1.5, 7.5], col_dividers=[0.5], xtick_top=True,
    )
    ax_b.tick_params(axis="x", pad=3.5)
    ax_b.tick_params(axis="y", pad=4.0)

    fig.text(0.16 / W2, 3.55 / H, "Clinical", fontsize=5.5, fontweight="bold", style="italic", color=SUB_INK, va="center", ha="left")
    fig.text(0.16 / W2, 2.34 / H, "Primary 6", fontsize=5.5, fontweight="bold", style="italic", color=SUB_INK, va="center", ha="left")
    fig.text(0.16 / W2, 1.12 / H, "Controls", fontsize=5.5, fontweight="bold", style="italic", color=SUB_INK, va="center", ha="left")

    cax = add_ax(fig, 2.02, 0.54, 2.48, 0.11)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.outline.set_linewidth(0.55)
    cbar.outline.set_edgecolor(SUB_INK)
    cbar.set_ticks([0.55, 0.65, 0.75, 0.85, 0.95])
    cbar.ax.tick_params(labelsize=5.5, length=2.0, width=0.55, colors=INK, pad=1.5)
    cbar.set_label("Patient / analysis-unit AUROC", fontsize=5.6, fontweight="bold", color=INK, labelpad=2.0)

    fig.text(
        4.72 / W2, 0.52 / H,
        "Dev OOF (col 1) | External cohorts (cols 2–5)\n"
        "Bold box = top AI model per external cohort",
        fontsize=5.5, style="italic", color=SUB_INK, ha="left", va="center", linespacing=1.22,
    )
    fig.text(
        0.16 / W2, 0.16 / H,
        "Int. (dev.) = integer BI-RADS stored in BUS-BRA (not external comparator); — = no BI-RADS comparator; *BUS-UCLM 36-pt cluster CI (desc.).",
        fontsize=5.5, style="italic", color=SUB_INK, ha="left", va="bottom",
    )

    save_v32_figure(fig, "Fig1_five_country_design_and_transfer")


# ==============================================================================
# FIG 2: BI-RADS Granularity, 6-Model Faceted Analysis-Set Comparison & Tie-Breaking
# ==============================================================================
def build_fig2(bundle: dict) -> None:
    pc = bundle["v32_pair_counts"]
    bi4_sub = pc["bi4_subcategory_pairs"]
    ov = pc["overall_n252"]
    rocs = load_breast_roc_curves(bundle)
    clin = bundle["breast_clinical_refs"]
    sub6_all = bundle["v32_breast_5subsets_dual_holm6"]
    sub6_ov = {r["model_key"]: r for r in sub6_all if r["subset_id"] == "overall_n252"}
    sub6_map = {(r["subset_id"], r["model_key"]): r for r in sub6_all}
    tb_by = {r["model_key"]: r for r in bundle["v32_birads4_tiebreak_6m"]}
    p6 = bundle["primary_6"]

    H = 8.70
    fig = init_fig(H)

    # ------------------------------------------------------------------
    # Panel a (Top-left): BrEaST (n=252) ROC curves + tie-loss wedge + cancer fractions inset (R3-m2)
    # ------------------------------------------------------------------
    add_panel_header(fig, 0.56, 8.40, H, "a", "BrEaST (n = 252): recorded grades vs collapsed ROC")
    ax_la = add_ax(fig, 0.34, 8.04, 3.24, 0.30)
    ax_la.axis("off")

    ax_a = add_ax(fig, 0.56, 5.56, 2.74, 2.42)
    clean_ax(ax_a, grid_axis=None)
    ax_a.grid(True, color=GRID_SUBTLE, linewidth=0.5, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.plot([0, 1], [0, 1], color=MID, ls="--", lw=0.85, zorder=1)

    ord_fpr, ord_tpr = np.asarray(rocs["birads_ord"]["fpr"]), np.asarray(rocs["birads_ord"]["tpr"])
    int_fpr, int_tpr = np.asarray(rocs["birads_int"]["fpr"]), np.asarray(rocs["birads_int"]["tpr"])
    fpr_grid = np.unique(np.r_[ord_fpr, int_fpr])
    ax_a.fill_between(fpr_grid, np.interp(fpr_grid, int_fpr, int_tpr), np.interp(fpr_grid, ord_fpr, ord_tpr), color="#FDE68A", alpha=0.55, zorder=1.5)

    roc_specs = [
        ("birads_ord", "Full 4a–4c", float(rocs["birads_ord"]["auroc"]), INK, "-", 1.65, 5.0),
        ("birads_int", "Merged 2–5", float(rocs["birads_int"]["auroc"]), MODEL_COL["birads_int"], "--", 1.35, 4.5),
        ("usfm_lora", "USFM-LoRA", float(rocs["usfm_lora"]["auroc"]), MODEL_COL["usfm_lora"], "-", 1.45, 4.2),
        ("effnetb0_frozen", "EffNet-B0", float(rocs["effnetb0_frozen"]["auroc"]), MODEL_COL["effnetb0_frozen"], "-", 1.15, 3.6),
        ("resnet50_frozen", "ResNet-50", float(rocs["resnet50_frozen"]["auroc"]), MODEL_COL["resnet50_frozen"], "-", 1.15, 3.2),
    ]
    leg_a = []
    for mk, lbl, auc_v, col, ls, lw, zo in roc_specs:
        d = rocs[mk]
        ax_a.plot(d["fpr"], d["tpr"], color=col, ls=ls, lw=lw, zorder=zo)
        leg_a.append(Line2D([0], [0], color=col, ls=ls, lw=lw, label=f"{lbl} ({auc_v:.3f})"))
    leg_a.append(Line2D([0], [0], color=MID, ls="--", lw=0.85, label="Chance (0.50)"))
    ax_la.legend(handles=leg_a, loc="center", ncol=3, frameon=False, fontsize=5.5, handlelength=1.2, handletextpad=0.28, columnspacing=1.0, labelspacing=0.22)

    p_delong_str = _fmt_sci_p(float(ov["delta_paired_delong_p"]), 2)
    wedge_txt = (
        f"Tie-loss wedge ({int(ov['new_ties']):,} new ties)\n"
        f"Δ = {fmt_minus(float(ov['change']), 5)} · P = {p_delong_str}"
    )
    ax_a.text(
        0.985, 0.55, wedge_txt, ha="right", va="center", fontsize=5.5, fontweight="bold", color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFBEB", ec="#D97706", lw=0.7), zorder=6,
    )

    # Bottom-right inset: BI-RADS 4a/4b/4c cancer fractions (R3-m2: lesion counts on bars; 851 pairs reserved for Panel d)
    ax_ins = ax_a.inset_axes([0.55, 0.06, 0.42, 0.35])
    clean_ax(ax_ins, grid_axis="y")
    ax_ins.patch.set_facecolor("white")
    ax_ins.patch.set_alpha(0.96)
    cats = [r["subcategory"] for r in bi4_sub]
    pcts = [float(r["malignancy_pct"]) for r in bi4_sub]
    fracs = [f"{int(r['n_malignant'])}/{int(r['n'])}" for r in bi4_sub]
    xi_ins = np.arange(len(cats), dtype=float)
    draw_chance_bars(ax_ins, xi_ins, pcts, width=0.56, color=["#93C5FD", "#F59E0B", CRIMSON], baseline=0.0, edgecolor="white", lw=0.5, alpha=0.95, zorder=3)
    for xv, pv, fr in zip(xi_ins, pcts, fracs):
        ax_ins.text(xv, pv + 3.0, f"{pv:.1f}%\n({fr})", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=INK, linespacing=1.02)
    ax_ins.set_xlim(-0.55, 2.55)
    ax_ins.set_ylim(0, 128)
    ax_ins.set_yticks([0, 50, 100])
    ax_ins.set_yticklabels(["0%", "50%", "100%"], fontsize=5.5)
    ax_ins.set_xticks(xi_ins)
    ax_ins.set_xticklabels(cats, fontsize=5.5, fontweight="bold")
    ax_ins.tick_params(axis="both", pad=1.2, length=2.0)
    ax_ins.set_title("BI-RADS 4 cancers (n = 139)", fontsize=5.5, fontweight="bold", color=INK, pad=2.0)

    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.5)
    ax_a.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.5)
    ax_a.set_xlabel("False positive rate (1 − Specificity)", fontsize=5.8, fontweight="bold")
    ax_a.set_ylabel("True positive rate (Sensitivity)", fontsize=5.8, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel b (Top-right): 6 primary models paired diverging bar chart on n = 252 (R1-m1)
    # ------------------------------------------------------------------
    add_panel_header(fig, 3.92, 8.40, H, "b", "All BrEaST lesions (n = 252): Model − Full vs Merged")
    ax_lb = add_ax(fig, 3.92, 8.04, 3.12, 0.28)
    ax_lb.axis("off")

    ax_b = add_ax(fig, 3.92, 5.56, 3.12, 2.42)
    clean_ax(ax_b, grid_axis="y")
    ax_b.axhline(0.0, color=MID, ls="--", lw=0.9, zorder=1)

    xb = np.arange(len(p6), dtype=float)
    bw_b = 0.34
    d_ords, err_ord_lo, err_ord_hi, cols_b = [], [], [], []
    d_ints, err_int_lo, err_int_hi = [], [], []
    for mk, _ in p6:
        r = sub6_ov[mk]
        do, di = float(r["delta_ai_minus_ord"]), float(r["delta_ai_minus_int"])
        d_ords.append(do)
        err_ord_lo.append(max(0.0, do - float(r["delta_ord_ci_lo"])))
        err_ord_hi.append(max(0.0, float(r["delta_ord_ci_hi"]) - do))
        d_ints.append(di)
        err_int_lo.append(max(0.0, di - float(r["delta_int_ci_lo"])))
        err_int_hi.append(max(0.0, float(r["delta_int_ci_hi"]) - di))
        cols_b.append(MODEL_COL[mk])

    draw_chance_bars(ax_b, xb - bw_b / 2, d_ords, width=bw_b, color=cols_b, yerr=[err_ord_lo, err_ord_hi], baseline=0.0, edgecolor="white", lw=0.55, alpha=0.95, zorder=3)
    draw_chance_bars(ax_b, xb + bw_b / 2, d_ints, width=bw_b, color=cols_b, yerr=[err_int_lo, err_int_hi], baseline=0.0, edgecolor="white", lw=0.55, hatch="///", alpha=0.78, zorder=3)

    r_usfm = sub6_ov["usfm_lora"]
    ax_b.annotate(
        f"USFM-LoRA {fmt_minus(float(r_usfm['delta_ai_minus_int']), 3, True)}\n(nom. P={float(r_usfm['p_delong_vs_int']):.3f}; Holm-6 P={float(r_usfm['p_holm6_vs_int']):.3f})",
        xy=(3 + bw_b / 2, float(r_usfm["delta_int_ci_hi"]) + 0.008),
        xytext=(2.80, 0.145), ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F5", ec=CRIMSON, lw=0.65),
        arrowprops=dict(arrowstyle="-|>,head_length=1.6,head_width=1.05", color=CRIMSON, lw=0.75), zorder=6,
    )
    ax_b.text(
        2.5, -0.244, "All 6 Model − Full: Holm-6 P ≤ 0.017 (pointwise 95% CI)",
        ha="center", va="center", fontsize=5.5, fontweight="bold", color=INK,
        bbox=dict(boxstyle="round,pad=0.16", fc="#F6F8FA", ec=RULE_GRAY, lw=0.6), zorder=6,
    )

    leg_b = [
        Patch(facecolor=SLATE_HDR, edgecolor="white", lw=0.5, label="Model − Full 4a–4c (solid)"),
        Patch(facecolor=SLATE_HDR, edgecolor="white", lw=0.5, hatch="///", alpha=0.78, label="Model − Merged 2–5 (hatched)"),
    ]
    ax_lb.legend(handles=leg_b, loc="center", ncol=2, frameon=False, fontsize=5.5, handlelength=1.35, handletextpad=0.35, columnspacing=1.0)
    ax_b.set_xlim(-0.55, 5.55)
    ax_b.set_ylim(-0.275, 0.222)
    ax_b.set_yticks([-0.20, -0.10, 0.0, 0.10])
    ax_b.set_yticklabels(["−0.20", "−0.10", "0", "+0.10"], fontsize=5.5)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([MODEL_SHORT[mk] for mk, _ in p6], fontsize=5.5, fontweight="bold", rotation=18, ha="right")
    ax_b.set_ylabel("ΔAUROC (Model − BI-RADS; >0 favors AI)", fontsize=5.7, fontweight="bold")

    # ------------------------------------------------------------------
    # Panel c (Middle FULL-WIDTH): 6-Model Faceted Small-Multiples Paired AUROC
    # Differences Across All 5 Analysis Sets (User Option 1!)
    # ------------------------------------------------------------------
    add_panel_header(fig, 0.32, 4.92, H, "c", "Paired AUROC differences across BrEaST analysis sets (all 6 primary models)", tag_dx=-0.20)

    # Top-right legend aligned with Panel c title
    ax_lc = add_ax(fig, 4.70, 4.86, 2.34, 0.24)
    ax_lc.axis("off")
    leg_c = [
        Line2D([0], [0], marker="o", color="none", mfc=INK, mec=INK, ms=4.5, label="Model − full"),
        Line2D([0], [0], marker="s", color="none", mfc="white", mec=INK, mew=1.15, ms=4.5, label="Model − merged"),
    ]
    ax_lc.legend(handles=leg_c, loc="center right", ncol=2, frameon=False, fontsize=5.7, handletextpad=0.25, columnspacing=1.15)

    sens_order = [
        ("overall_n252", "All lesions", 252),
        ("excl_12_postbiopsy_b3_n240", "Exclude 12", 240),
        ("all_biopsy_n197", "Biopsy only", 197),
        ("prebiopsy_4a5_n185", "4a–5", 185),
        ("birads4_n139", "4a–4c", 139),
    ]
    n_rows_c = len(sens_order)

    # Background zebra + row labels canvas spanning full width
    y_c_bot, h_c_plot = 2.94, 1.56
    ax_c_bg = add_ax(fig, 0.14, y_c_bot, 6.92, h_c_plot + 0.30)
    ax_c_bg.set_xlim(0.0, 6.92)
    ax_c_bg.set_ylim(n_rows_c - 0.5, -1.45)  # top header zone in [-1.45, -0.5]
    ax_c_bg.axis("off")

    # Header labels on left + crisp light horizontal divider under headers
    ax_c_bg.text(0.06, -0.92, "Analysis set", fontsize=5.7, fontweight="bold", color=SLATE_HDR, ha="left", va="center")
    ax_c_bg.text(1.06, -0.92, "n", fontsize=5.7, fontweight="bold", color=SLATE_HDR, ha="right", va="center")
    ax_c_bg.plot([0.02, 6.88], [-0.52, -0.52], color=RULE_GRAY, lw=0.65, zorder=2)

    for ri, (_, rlbl, rn) in enumerate(sens_order):
        if ri % 2 == 1:
            ax_c_bg.add_patch(Rectangle((0.02, ri - 0.48), 6.86, 0.96, facecolor=ZEBRA_FILL, edgecolor="none", zorder=0))
        ax_c_bg.text(0.06, ri, rlbl, fontsize=5.7, fontweight="bold", color=INK, ha="left", va="center")
        ax_c_bg.text(1.06, ri, str(rn), fontsize=5.7, fontweight="normal", color=SUB_INK, ha="right", va="center")

    # Six model facets cleanly spaced across x = 1.32 .. 7.00
    x_f0 = 1.34
    w_f = 0.87
    gap_f = 0.09
    for mi, (mk, _) in enumerate(p6):
        xf = x_f0 + mi * (w_f + gap_f)
        col_m = MODEL_COL[mk]
        # Model title + colored horizontal accent bar in background canvas coords (shifted by -0.14)
        xc_bg = (xf - 0.14) + w_f / 2.0
        ax_c_bg.text(xc_bg, -0.98, MODEL_SHORT[mk], fontsize=5.75, fontweight="bold", color=INK, ha="center", va="center")
        ax_c_bg.plot([xf - 0.14 + 0.04, xf - 0.14 + w_f - 0.04], [-0.62, -0.62], color=col_m, lw=1.9, solid_capstyle="butt", zorder=3)

        ax_f = add_ax(fig, xf, y_c_bot, w_f, h_c_plot)
        ax_f.set_facecolor("none")
        ax_f.set_xlim(-0.29, 0.29)
        ax_f.set_ylim(n_rows_c - 0.5, -0.5)
        ax_f.axvline(0.0, color=MID, ls="--", lw=0.80, zorder=1)
        for gx in (-0.2, 0.2):
            ax_f.axvline(gx, color=GRID_SUBTLE, ls="-", lw=0.55, zorder=0.5)

        for ri, (sid, _, _) in enumerate(sens_order):
            rec = sub6_map[(sid, mk)]
            # Model - full (filled circle, upper offset)
            do = float(rec["delta_ai_minus_ord"])
            dolo = max(0.0, do - float(rec["delta_ord_ci_lo"]))
            dohi = max(0.0, float(rec["delta_ord_ci_hi"]) - do)
            ax_f.errorbar(
                do, ri - 0.16, xerr=[[dolo], [dohi]],
                fmt="o", color=col_m, mfc=col_m, mec=col_m, ms=3.8,
                elinewidth=0.95, capsize=1.6, capthick=0.75, zorder=4,
            )
            # Model - merged (open white square, lower offset; omitted on 4a-4c where merged = 0.500 constant)
            if sid != "birads4_n139" and rec["delta_ai_minus_int"] is not None:
                di = float(rec["delta_ai_minus_int"])
                dilo = max(0.0, di - float(rec["delta_int_ci_lo"]))
                dihi = max(0.0, float(rec["delta_int_ci_hi"]) - di)
                ax_f.errorbar(
                    di, ri + 0.16, xerr=[[dilo], [dihi]],
                    fmt="s", color=col_m, mfc="white", mec=col_m, mew=1.05, ms=3.7,
                    elinewidth=0.95, capsize=1.6, capthick=0.75, zorder=4,
                )

        ax_f.spines["top"].set_visible(False)
        ax_f.spines["right"].set_visible(False)
        ax_f.spines["left"].set_visible(False)
        ax_f.spines["bottom"].set_color(INK)
        ax_f.spines["bottom"].set_linewidth(0.65)
        ax_f.set_yticks([])
        ax_f.set_xticks([-0.2, 0.0, 0.2])
        ax_f.set_xticklabels(["−0.2", "0", "+0.2"], fontsize=5.5, color=SUB_INK)
        ax_f.tick_params(axis="x", length=2.2, width=0.6, pad=1.8, colors=SUB_INK)

    fig.text(
        4.18 / W2, 2.57 / H,
        "AUROC difference (pointwise 95% bootstrap CI) · Positive values favor the model (4a–4c merged is constant 0.500)",
        fontsize=5.6, color=SUB_INK, ha="center", va="bottom",
    )

    # ------------------------------------------------------------------
    # Panel d (Bottom FULL-WIDTH): Exploratory BI-RADS 4 Tie-Breaking + 851-Pair Card (R2-m1 & R3-m2)
    # ------------------------------------------------------------------
    add_panel_header(fig, 0.56, 2.22, H, "d", "Exploratory BI-RADS 4 within-subcategory tie-breaking (n = 139; 851 same-grade pairs)")
    ax_d = add_ax(fig, 0.56, 0.54, 4.18, 1.54)
    clean_ax(ax_d, grid_axis="y")
    ax_d.axhline(0.50, color=MID, ls="--", lw=0.85, zorder=1)

    xd = np.arange(len(p6), dtype=float)
    ord_bi4_auc = float(tb_by[p6[0][0]]["BI4_ordinal_auc"])
    gains = [float(tb_by[mk]["BI4_tiebreak_gain"]) for mk, _ in p6]
    tot_aucs = [ord_bi4_auc + g for g in gains]
    glo = [max(0.0, g - float(tb_by[mk]["gain_lo"])) for (mk, _), g in zip(p6, gains)]
    ghi = [max(0.0, float(tb_by[mk]["gain_hi"]) - g) for (mk, _), g in zip(p6, gains)]
    cols_d = [MODEL_COL[mk] for mk, _ in p6]

    draw_chance_bars(ax_d, xd, np.full(len(p6), ord_bi4_auc), width=0.50, color="#CBD5E1", baseline=0.50, edgecolor="white", lw=0.55, alpha=0.90, zorder=2)
    ax_d.bar(xd, gains, width=0.50, bottom=ord_bi4_auc, color=cols_d, edgecolor="white", linewidth=0.55, alpha=0.95, zorder=3)
    ax_d.errorbar(xd, tot_aucs, yerr=[glo, ghi], fmt="none", ecolor=INK, elinewidth=0.75, capsize=1.4, capthick=0.65, zorder=4.5)
    ax_d.plot([-0.48, 5.45], [ord_bi4_auc, ord_bi4_auc], color=INK, ls=":", lw=0.90, zorder=4)

    for xi, (mk, _), g, top_err in zip(xd, p6, gains, ghi):
        is_sig = bool(tb_by[mk]["gain_unadjusted_ci_excludes_zero"])
        star = "*" if is_sig else ""
        ax_d.text(
            xi, ord_bi4_auc + g + top_err + 0.008, f"+{g:.3f}{star}",
            ha="center", va="bottom", fontsize=5.5, fontweight=("bold" if is_sig else "normal"),
            color=(CRIMSON if is_sig else INK),
        )

    ax_d.set_xlim(-0.55, 5.55)
    ax_d.set_ylim(0.50, 0.995)
    ax_d.set_yticks([0.50, 0.65, 0.80, 0.95])
    ax_d.set_yticklabels(["0.50", "0.65", "0.80", "0.95"], fontsize=5.5)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([MODEL_SHORT[mk] for mk, _ in p6], fontsize=5.55, fontweight="bold")
    ax_d.set_ylabel("BI-RADS 4 AUROC\n(unadj. 95% CI)", fontsize=5.7, fontweight="bold")

    # Right summary card for Panel d: 851 same-grade pairs + legend + exploratory caveat (R2-m1 & R3-m2)
    ax_dc = add_ax(fig, 4.92, 0.54, 2.12, 1.54)
    ax_dc.set_xlim(0, 1)
    ax_dc.set_ylim(0, 1)
    ax_dc.axis("off")
    ax_dc.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.02,rounding_size=0.04", fc="#F8FAFC", ec=RULE_GRAY, lw=0.7))
    p_4a, p_4b, p_4c = [int(r["discordant_pairs"]) for r in bi4_sub]
    card_lines = [
        ("Same-grade tie pool (851 pairs)", 5.65, "bold", INK),
        (f"• 4a: 1M × 43B = {p_4a} pairs", 5.5, "normal", INK),
        (f"• 4b: 16M × 30B = {p_4b} pairs", 5.5, "normal", INK),
        (f"• 4c: 41M × 8B = {p_4c} pairs", 5.5, "normal", INK),
        (f"Base: BI-4 ordinal = {ord_bi4_auc:.3f} (gray)", 5.5, "normal", SUB_INK),
        ("*Unadjusted 95% CI > 0 only for", 5.5, "bold", CRIMSON),
        ("  frozen probes (USFM-LP, MAE-LP);", 5.5, "normal", CRIMSON),
        ("  exploratory rank-only (no joint model).", 5.5, "italic", SUB_INK),
    ]
    yy = 0.92
    for txt, fs, style, col in card_lines:
        fw = "bold" if style == "bold" else "normal"
        fst = "italic" if style == "italic" else "normal"
        ax_dc.text(0.07, yy, txt, fontsize=fs, fontweight=fw, style=fst, color=col, va="top", ha="left")
        yy -= 0.115

    save_v32_figure(fig, "Fig2_birads_granularity_and_tiebreaking")


# ==============================================================================
# FIG 3: Cross-Cohort Architecture Comparison & Adaptation-Depth Ladder
# ==============================================================================
def build_fig3(bundle: dict) -> None:
    auc_map = get_auc_matrix_v32(bundle)
    t2 = {(r["cohort"], r["model_key"]): r for r in bundle["table_02_pure_public"]}
    vit_whu = bundle["vit_lora_vs_r50_whu"]
    pt_delong = bundle["pretraining_domain_delong"]
    whu_rocs = load_whu_roc_curves(bundle)

    def get_pt(coh: str, m1: str, m2: str) -> dict:
        for r in pt_delong:
            if r["cohort"] == coh and r["model_1_key"] == m1 and r["model_2_key"] == m2:
                return r
        raise KeyError((coh, m1, m2))

    H = 6.75
    fig = init_fig(H)

    add_panel_header(fig, 0.54, 6.45, H, "a", "BUSI-WHU (n = 816): 7-model ROC curves")
    ax_a = add_ax(fig, 0.54, 3.60, 2.74, 2.74)
    clean_ax(ax_a, grid_axis=None)
    ax_a.grid(True, color=GRID_SUBTLE, linewidth=0.5, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.plot([0, 1], [0, 1], color=MID, ls="--", lw=0.85, zorder=1)

    whu_order = [
        ("usfm_lora", True, "-", 1.45, 5.0),
        ("effnetb0_frozen", True, "-", 1.25, 4.5),
        ("imagenet_vit_lora", False, "-.", 1.30, 4.3),
        ("resnet50_frozen", True, "-", 1.20, 3.8),
        ("usfmae_lora", True, "-", 1.15, 3.4),
        ("usfmae_lp", True, "--", 1.15, 3.0),
        ("usfm_lp", True, "--", 1.15, 2.6),
    ]
    leg_a = []
    for mk, _, ls, lw, zo in whu_order:
        rc = whu_rocs[mk]
        col = MODEL_COL[mk]
        ax_a.plot(rc["fpr"], rc["tpr"], color=col, ls=ls, lw=lw, zorder=zo)
        auc_v = float(rc["auroc"])
        if mk == "resnet50_frozen":
            lbl = f"{MODEL_SHORT[mk]} {auc_v:.3f} (Ref.)"
        elif mk == "imagenet_vit_lora":
            d = float(vit_whu["delta"])
            pv = float(vit_whu["p_delong"])
            lbl = f"{MODEL_SHORT[mk]} {auc_v:.3f} ({fmt_minus(d, 3, True)}, nom. {fmt_p_compact(pv)})"
        else:
            rec = t2[("BUSI-WHU", mk)]
            d = float(rec["delta_vs_r50"])
            pv = float(rec["p_holm5_whu_coprimary"])
            lbl = f"{MODEL_SHORT[mk]} {auc_v:.3f} ({fmt_minus(d, 3, True)}, {fmt_p_compact(pv, 'Holm P')})"
        leg_a.append(Line2D([0], [0], color=col, ls=ls, lw=lw, label=lbl))

    leg = ax_a.legend(
        handles=leg_a, loc="lower right", bbox_to_anchor=(0.99, 0.02),
        frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
        fontsize=5.5, handlelength=1.05, handletextpad=0.30, labelspacing=0.20, borderpad=0.25,
    )
    leg.set_zorder(6)
    ax_a.set_xlim(-0.02, 1.02)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.6)
    ax_a.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=5.6)
    ax_a.set_xlabel("False positive rate (1 − Specificity)", fontsize=5.9, fontweight="bold")
    ax_a.set_ylabel("True positive rate (Sensitivity)", fontsize=5.9, fontweight="bold")

    add_panel_header(fig, 3.92, 6.45, H, "b", "Matched patch-16 LoRA (~86M; BEiT vs ViT)")
    ax_lb = add_ax(fig, 3.92, 6.10, 3.12, 0.28)
    ax_lb.axis("off")

    ax_b = add_ax(fig, 3.92, 3.84, 3.12, 2.22)
    clean_ax(ax_b, grid_axis="y")
    ax_b.axhline(0.50, color=MID, ls="--", lw=0.85, zorder=1)
    ext_cohs = ["BrEaST", "BUSI-WHU", "BUSI_Cairo_dedup497", "BUS_UCLM_2025"]
    xs_b = np.arange(len(ext_cohs), dtype=float)
    ax_b.axvspan(2.54, 3.46, color="#F3F5F8", zorder=0)
    for vx in (0.5, 1.5, 2.5):
        ax_b.axvline(vx, color=GRID_SUBTLE, lw=0.6, zorder=0.5)

    tri = [("imagenet_vit_lora", "ImageNet-ViT (ViT)", -0.24), ("usfm_lora", "USFM (BEiT)", 0.00), ("usfmae_lora", "USF-MAE (ViT)", +0.24)]
    leg_b = []
    for mk, lbl, dx in tri:
        col = MODEL_COL[mk]
        vals_m, elo_m, ehi_m = [], [], []
        for coh in ext_cohs:
            rec = auc_map[(coh, mk)]
            v, lo, hi = float(rec["auroc"]), float(rec["ci_lo"]), float(rec["ci_hi"])
            vals_m.append(v); elo_m.append(max(0.0, v - lo)); ehi_m.append(max(0.0, hi - v))
        draw_chance_bars(ax_b, xs_b + dx, vals_m, width=0.22, color=col, yerr=[elo_m, ehi_m], baseline=0.50, edgecolor="white", lw=0.5, alpha=0.93, zorder=3, cap_size=1.2)
        leg_b.append(Patch(facecolor=col, edgecolor="white", lw=0.5, label=lbl))

    p_br = get_pt("BrEaST", "imagenet_vit_lora", "usfm_lora")["p_delong"]
    p_whu = get_pt("BUSI-WHU", "imagenet_vit_lora", "usfmae_lora")["p_delong"]
    p_c1 = get_pt("BUSI_Cairo_dedup497", "imagenet_vit_lora", "usfm_lora")["p_delong"]
    p_c2 = get_pt("BUSI_Cairo_dedup497", "imagenet_vit_lora", "usfmae_lora")["p_delong"]
    ax_b.text(0.0, 0.935, f"USFM>ViT\n{fmt_p_compact(p_br)}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=MODEL_TEXT_COL["usfm_lora"])
    ax_b.text(1.0, 0.822, f"ViT>MAE\n{fmt_p_compact(p_whu)}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=MODEL_COL["imagenet_vit_lora"])
    ax_b.text(1.94, 0.946, f"ViT>USFM {fmt_p_compact(p_c1)}\nViT>MAE {fmt_p_compact(p_c2)}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=MODEL_COL["imagenet_vit_lora"])
    ax_b.text(3.0, 1.005, "36-pt\ncluster CI", ha="center", va="bottom", fontsize=5.5, style="italic", color=SUB_INK)

    ax_b.set_xlim(-0.48, 3.48)
    ax_b.set_ylim(0.50, 1.090)
    ax_b.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    ax_b.set_yticklabels(["0.50", "0.60", "0.70", "0.80", "0.90", "1.00"], fontsize=5.5)
    ax_b.set_xticks(xs_b)
    ax_b.set_xticklabels(["BrEaST\n(252)", "BUSI-WHU\n(816)", "BUSI Cairo\n(497)", "BUS-UCLM*\n(36p/41u)"], fontsize=5.5, fontweight="bold")
    ax_b.set_ylabel("External AUROC (95% CI)", fontsize=5.9, fontweight="bold")
    ax_lb.legend(handles=leg_b, loc="center", ncol=3, frameon=False, fontsize=5.5, handlelength=1.1, handletextpad=0.28, columnspacing=0.95)
    fig.text(
        3.92 / W2, 3.24 / H,
        "Note: USFM uses BEiT avg-pool + rel. pos. bias;\nImageNet-ViT & USF-MAE use ViT CLS-token pooling.",
        fontsize=5.5, style="italic", color=SUB_INK, ha="left", va="bottom", linespacing=1.18,
    )

    add_panel_header(
        fig, 0.54, 2.94, H, "c",
        "Joint adaptation-setting ladder (Frozen LP vs LoRA-light vs LoRA-std) across four cohorts",
    )
    ax_lc = add_ax(fig, 0.58, 2.60, 6.20, 0.26)
    ax_lc.axis("off")
    ax_c1 = add_ax(fig, 0.58, 0.58, 2.92, 1.84)
    ax_c2 = add_ax(fig, 3.84, 0.58, 2.92, 1.84)

    coh_styles = [
        ("BrEaST", "#D55E00", "-", "o", "BrEaST (252)", -0.15),
        ("BUSI-WHU", "#009E73", "-", "s", "BUSI-WHU (816)", -0.05),
        ("BUSI_Cairo_dedup497", "#0072B2", "-", "^", "BUSI Cairo (497)", +0.05),
        ("BUS_UCLM_2025", "#57606A", "--", "D", "BUS-UCLM (36 pts / 41 u; desc.)", +0.15),
    ]
    xs_lad = np.array([0.0, 1.0, 2.0])
    for ax, title_s, seq in [(ax_c1, "USFM (BEiT-B/16)", ["usfm_lp", "usfm_lora_light", "usfm_lora"]), (ax_c2, "USF-MAE (ViT-B/16)", ["usfmae_lp", "usfmae_lora_light", "usfmae_lora"])]:
        clean_ax(ax, grid_axis="y")
        ax.set_title(title_s, fontsize=6.0, fontweight="bold", color=INK, pad=3.0)
        for coh, col, ls, sym, _, jx in coh_styles:
            ys = [auc_map[(coh, m)]["auroc"] for m in seq]
            lo = [auc_map[(coh, m)]["ci_lo"] for m in seq]
            hi = [auc_map[(coh, m)]["ci_hi"] for m in seq]
            yerr = [[max(0.0, y - l) for y, l in zip(ys, lo)], [max(0.0, h - y) for y, h in zip(ys, hi)]]
            ax.errorbar(xs_lad + jx, ys, yerr=yerr, color=col, ls=ls, lw=1.25, marker=sym, mfc=col, mec="white", mew=0.4, ms=4.0, elinewidth=0.75, capsize=1.4, alpha=0.92, zorder=4)
        ax.set_xlim(-0.34, 2.34)
        ax.set_ylim(0.42, 0.99)
        ax.set_yticks([0.50, 0.60, 0.70, 0.80, 0.90])
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Frozen LP\n(0 blocks)", "LoRA-light\n(r=4, blk 10–11)", "LoRA-std\n(r=8, blk 8–11)"], fontsize=5.6, fontweight="bold")
    ax_c1.set_ylabel("External AUROC (95% CI)", fontsize=5.9, fontweight="bold")
    ax_c2.set_yticklabels([])
    leg_c = [Line2D([0], [0], color=col, ls=ls, lw=1.25, marker=sym, mfc=col, mec="white", ms=4.2, label=clbl) for _, col, ls, sym, clbl, _ in coh_styles]
    ax_lc.legend(handles=leg_c, loc="center", ncol=4, frameon=False, fontsize=5.55, handlelength=1.7, handletextpad=0.38, columnspacing=1.05)

    save_v32_figure(fig, "Fig3_cross_cohort_architecture_and_ladder")
