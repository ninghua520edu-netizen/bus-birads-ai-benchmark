#!/usr/bin/env python3
"""Stage 1.5 Step 3: Pure-CPU Dedup Sensitivity Check for BUSI-WHU (n=816 -> 813)
and BUS_UCLM_2025 (n=41 -> 40).

Keeps pre-registered v2.0 primary denominators intact and verifies robustness when
excluding cross-patient pHash duplicate/discordant pairs identified in S1.5-2.
"""
from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

SUPP_ROOT = Path(os.environ.get("BUS_SUPP_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(SUPP_ROOT))

from common_p0_p2 import B_BOOT, SEED, SUPP_OUT, V2_OUT, auc_ci, delong_roc_test, make_boot_sets, paired_auc  # noqa: E402

OUT_S15 = SUPP_ROOT / "outputs_s15"
P04_DIR = SUPP_OUT / "p0_4_fifth_cohort"
V2_UNI = V2_OUT / "predictions/unified_6model_patient_predictions_v2.csv"

WHU_EXCLUDE_PATS = {"203", "10043", "604"}
UCLM_EXCLUDE_UNITS = {"UCLM_CHCO"}

PRIMARY_6 = [
    ("resnet50_frozen", "ResNet-50 (S0)", "v2_primary_6"),
    ("effnetb0_frozen", "EfficientNet-B0 (S0)", "v2_primary_6"),
    ("usfm_lp", "USFM-LP (S0)", "v2_primary_6"),
    ("usfm_lora", "USFM-LoRA (S0)", "v2_primary_6"),
    ("usfmae_lp", "USF-MAE-LP (S0)", "v2_primary_6"),
    ("usfmae_lora", "USF-MAE-LoRA (S0)", "v2_primary_6"),
]

P0_WHU_SPECS = [
    ("imagenet_vit_lp", "ImageNet-ViT-LP (P0-1)", "p0_1_controls", SUPP_OUT / "p0_1_imagenet_vit/predictions/imagenet_vit_lp_whu_patient.csv"),
    ("imagenet_vit_lora", "ImageNet-ViT-LoRA (P0-1)", "p0_1_controls", SUPP_OUT / "p0_1_imagenet_vit/predictions/imagenet_vit_lora_whu_patient.csv"),
    ("effnetb0_direct_stretch", "EffNetB0-DirectStretch (P0-2)", "p0_2_controls", SUPP_OUT / "p0_2_preprocessing_matched/predictions/effnetb0_direct_stretch_whu_patient.csv"),
    ("usfm_lora_letterbox", "USFM-LoRA-Letterbox (P0-2)", "p0_2_controls", SUPP_OUT / "p0_2_preprocessing_matched/predictions/usfm_lora_letterbox_whu_patient.csv"),
    ("effnetb0_whole_384", "EffNetB0-Whole384 (P0-3)", "p0_3_controls", SUPP_OUT / "p0_3_roi_and_highres384/predictions/effnetb0_whole_384_whu_patient.csv"),
    ("effnetb0_bbox_roi20_224", "EffNetB0-BBoxROI20 (P0-3)", "p0_3_controls", SUPP_OUT / "p0_3_roi_and_highres384/predictions/effnetb0_bbox_roi20_224_whu_patient.csv"),
    ("usfm_lora_bbox_roi20_224", "USFM-LoRA-BBoxROI20 (P0-3)", "p0_3_controls", SUPP_OUT / "p0_3_roi_and_highres384/predictions/usfm_lora_bbox_roi20_224_whu_patient.csv"),
]


def main() -> int:
    t0 = time.time()
    OUT_S15.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    auc_vecs: list[dict] = []
    delong_vecs: list[dict] = []

    # 1. BUSI-WHU (n=816 -> n=813) across all 13 single-source models
    uni = pd.read_csv(V2_UNI)
    whu_v2 = uni[uni["cohort"] == "BUSI-WHU"].copy()
    whu_v2["patient_id"] = whu_v2["pid_str"].astype(str)
    whu_v2 = whu_v2.rename(columns={"malignancy_gt": "label"}).sort_values("patient_id").reset_index(drop=True)
    assert len(whu_v2) == 816

    # Build full 13-model wide table on n=816 and n=813
    wide_816 = whu_v2[["patient_id", "label"] + [f"logit_{mk}" for mk, _, _ in PRIMARY_6]].copy()
    for mk, ml, grp, path in P0_WHU_SPECS:
        df_m = pd.read_csv(path)
        df_m["patient_id"] = df_m["patient_id"].astype(str)
        wide_816 = wide_816.merge(
            df_m[["patient_id", "label", "logit"]].rename(columns={"label": f"lab_{mk}", "logit": f"logit_{mk}"}),
            on="patient_id",
        )
        assert (wide_816["label"] == wide_816[f"lab_{mk}"]).all(), f"Label mismatch on {mk}"
    assert len(wide_816) == 816

    wide_813 = wide_816[~wide_816["patient_id"].isin(WHU_EXCLUDE_PATS)].sort_values("patient_id").reset_index(drop=True)
    assert len(wide_813) == 813
    y816 = wide_816["label"].to_numpy(dtype=int)
    y813 = wide_813["label"].to_numpy(dtype=int)
    assert int(y813.sum()) == 255 and int((y813 == 0).sum()) == 558

    bs_813 = make_boot_sets(wide_813["patient_id"].to_numpy(), y813, True, seed=SEED, B=B_BOOT)
    r50_813 = wide_813["logit_resnet50_frozen"].to_numpy(dtype=np.float64)
    r50_816 = wide_816["logit_resnet50_frozen"].to_numpy(dtype=np.float64)

    p_raw_holm5_813 = []
    p_raw_holm5_816 = []
    whu_primary_keys = []
    whu_rows_idx = []

    for mk, ml, grp in PRIMARY_6 + [(m, l, g) for m, l, g, _ in P0_WHU_SPECS]:
        z816 = wide_816[f"logit_{mk}"].to_numpy(dtype=np.float64)
        z813 = wide_813[f"logit_{mk}"].to_numpy(dtype=np.float64)
        auc816 = float(roc_auc_score(y816, z816))
        auc813, lo813, hi813 = auc_ci(y813, z813, bs_813)

        if mk == "resnet50_frozen":
            delta813, dlo813, dhi813, p_dl813 = 0.0, 0.0, 0.0, 1.0
            p_dl816 = 1.0
        else:
            pa = paired_auc(y813, z813, r50_813, bs_813)
            delta813, dlo813, dhi813, p_dl813 = pa["delta"], pa["ci_lo"], pa["ci_hi"], pa["p_delong"]
            p_dl816 = float(delong_roc_test(y816, z816, r50_816)["p_value"])

        row = {
            "cohort": "BUSI-WHU",
            "n_primary": 816,
            "n_dedup": 813,
            "group": grp,
            "model_key": mk,
            "model_label": ml,
            "auroc_primary": auc816,
            "auroc_dedup": auc813,
            "ci_lo_dedup": lo813,
            "ci_hi_dedup": hi813,
            "shift_dedup_minus_primary": auc813 - auc816,
            "delta_vs_r50_dedup": delta813,
            "delta_ci_lo_dedup": dlo813,
            "delta_ci_hi_dedup": dhi813,
            "p_delong_vs_r50_primary": p_dl816,
            "p_delong_vs_r50_dedup": p_dl813,
            "p_holm5_primary": np.nan,
            "p_holm5_dedup": np.nan,
        }
        rows.append(row)
        if grp == "v2_primary_6" and mk != "resnet50_frozen":
            whu_primary_keys.append(mk)
            whu_rows_idx.append(len(rows) - 1)
            p_raw_holm5_816.append(p_dl816)
            p_raw_holm5_813.append(p_dl813)
            delong_vecs.append({
                "id": f"S15_7__BUSI-WHU_dedup813__{mk}_vs_resnet50_frozen",
                "n": 813,
                "y": y813.tolist(),
                "scores_1": z813.tolist(),
                "scores_2": r50_813.tolist(),
                "py_delta_auc": delta813,
                "py_p_value": p_dl813,
            })

        auc_vecs.append({
            "id": f"S15_7__BUSI-WHU_dedup813__{mk}__whole",
            "n": 813,
            "y": y813.tolist(),
            "scores": z813.tolist(),
            "py_auc": auc813,
        })

    _, padj_816, _, _ = multipletests(p_raw_holm5_816, method="holm")
    _, padj_813, _, _ = multipletests(p_raw_holm5_813, method="holm")
    for idx, p816_h, p813_h in zip(whu_rows_idx, padj_816, padj_813):
        rows[idx]["p_holm5_primary"] = float(p816_h)
        rows[idx]["p_holm5_dedup"] = float(p813_h)
        assert (p816_h < 0.05) == (p813_h < 0.05), f"Holm-5 significance flipped for {rows[idx]['model_key']}!"

    # Also compute direct ImageNet-ViT-LoRA vs USFM-LoRA and vs USF-MAE-LoRA on WHU 813
    vit_z = wide_813["logit_imagenet_vit_lora"].to_numpy(dtype=np.float64)
    for fm_k in ("usfm_lora", "usfmae_lora"):
        fm_z = wide_813[f"logit_{fm_k}"].to_numpy(dtype=np.float64)
        pa_vf = paired_auc(y813, vit_z, fm_z, bs_813)
        delong_vecs.append({
            "id": f"S15_7__BUSI-WHU_dedup813__imagenet_vit_lora_vs_{fm_k}",
            "n": 813,
            "y": y813.tolist(),
            "scores_1": vit_z.tolist(),
            "scores_2": fm_z.tolist(),
            "py_delta_auc": pa_vf["delta"],
            "py_p_value": pa_vf["p_delong"],
        })
        print(f"  [WHU 813] ViT-LoRA vs {fm_k}: delta={pa_vf['delta']:+.4f} (P={pa_vf['p_delong']:.4e})", flush=True)

    # 2. BUS_UCLM_2025 (n=41 -> n=40 excluding UCLM_CHCO) across all 24 models
    uclm_all = pd.read_csv(P04_DIR / "bus_uclm_all_models_patient_logits.csv")
    uclm_40_base = uclm_all[(uclm_all["model_key"] == "resnet50_frozen") & (~uclm_all["patient_id"].isin(UCLM_EXCLUDE_UNITS))].sort_values("patient_id").reset_index(drop=True)
    assert len(uclm_40_base) == 40
    y40 = uclm_40_base["label"].to_numpy(dtype=int)
    assert int(y40.sum()) == 16 and int((y40 == 0).sum()) == 24
    bs_40 = make_boot_sets(uclm_40_base["patient_id"].to_numpy(), y40, True, seed=SEED, B=B_BOOT)
    r50_40 = uclm_40_base["logit"].to_numpy(dtype=np.float64)

    for (grp, mk, ml), gdf in uclm_all.groupby(["group", "model_key", "model_label"], sort=False):
        g41 = gdf.sort_values("patient_id").reset_index(drop=True)
        g40 = g41[~g41["patient_id"].isin(UCLM_EXCLUDE_UNITS)].sort_values("patient_id").reset_index(drop=True)
        assert len(g40) == 40
        auc41 = float(roc_auc_score(g41["label"], g41["logit"]))
        z40 = g40["logit"].to_numpy(dtype=np.float64)
        auc40, lo40, hi40 = auc_ci(y40, z40, bs_40)
        if mk == "resnet50_frozen":
            delta40, dlo40, dhi40, p_dl40 = 0.0, 0.0, 0.0, 1.0
        else:
            pa = paired_auc(y40, z40, r50_40, bs_40)
            delta40, dlo40, dhi40, p_dl40 = pa["delta"], pa["ci_lo"], pa["ci_hi"], pa["p_delong"]
        rows.append({
            "cohort": "BUS_UCLM_2025",
            "n_primary": 41,
            "n_dedup": 40,
            "group": grp,
            "model_key": mk,
            "model_label": ml,
            "auroc_primary": auc41,
            "auroc_dedup": auc40,
            "ci_lo_dedup": lo40,
            "ci_hi_dedup": hi40,
            "shift_dedup_minus_primary": auc40 - auc41,
            "delta_vs_r50_dedup": delta40,
            "delta_ci_lo_dedup": dlo40,
            "delta_ci_hi_dedup": dhi40,
            "p_delong_vs_r50_primary": np.nan,
            "p_delong_vs_r50_dedup": p_dl40,
            "p_holm5_primary": np.nan,
            "p_holm5_dedup": np.nan,
        })
        auc_vecs.append({
            "id": f"S15_7__BUS_UCLM_dedup40__{mk}__whole",
            "n": 40,
            "y": y40.tolist(),
            "scores": z40.tolist(),
            "py_auc": auc40,
        })

    df_out = pd.DataFrame(rows)
    assert len(df_out) == 37
    df_out.to_csv(OUT_S15 / "Table_S15_7_whu_uclm_dedup_sensitivity.csv", index=False)
    (OUT_S15 / "whu_uclm_dedup_sens_r_vectors.json").write_text(
        json.dumps({"auc": auc_vecs, "delong": delong_vecs}, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    whu_max_shift = float(df_out[df_out["cohort"] == "BUSI-WHU"]["shift_dedup_minus_primary"].abs().max())
    uclm_max_shift = float(df_out[df_out["cohort"] == "BUS_UCLM_2025"]["shift_dedup_minus_primary"].abs().max())
    print(f"[07b_s15] Complete in {time.time()-t0:.1f}s | WHU max|shift|={whu_max_shift:.5f} | UCLM max|shift|={uclm_max_shift:.5f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
