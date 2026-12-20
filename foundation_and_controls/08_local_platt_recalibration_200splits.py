#!/usr/bin/env python3
"""P2-6 (Isolated Pure-Public Supplemental Experiment):
Local Small-Sample Recalibration Learning Curve across all 6 locked v2.0 architectures.

Evaluates how many local labeled clinical cases (n_cal = 20, 30, 50, 75, 100[, 150]) are required
for local recalibration to outperform development-locked Temperature / Platt calibration on
held-out patients from the same target pure-public cohort (200 stratified repeats per n_cal):
  1. Dev-Locked Temp (n_cal = 0 baseline)
  2. Dev-Locked Platt (n_cal = 0 baseline)
  3. Local Intercept-Only Update (exact brentq CITL shift on dev-locked temp logits)
  4. Local Temperature Scaling (1-DOF local T on raw ensemble logits)
  5. Local Logistic Recalibration / Platt (2-DOF intercept + slope, L2-regularized Ridge/L-BFGS)

Cohorts (100% pure-public):
  - BrEaST (n=252 -> n_cal=[20, 30, 50, 75, 100], 150 rows)
  - BUSI-WHU (n=816 -> n_cal=[20, 30, 50, 75, 100, 150], 180 rows)
  - BUSI_Cairo (n=629 -> n_cal=[20, 30, 50, 75, 100, 150], 180 rows)
Total = 510 rows.

Also computes logistic calibration slope via `fit_slope_damped` and persists deterministic
spot-check held-out (y_te, p_te, citl, slope, brier) vectors (at n_cal=50, rep=0, seed=SEED+50)
for DevLocked_Temp, DevLocked_Platt, and Local_Platt_2DOF across all 6 models and 3 cohorts
into `outputs/p2_local_recal/p2_calib_spotcheck_vectors.json` for independent R 4.5.3 verification.

Strictly read-only on `paper1_v2_realbus/outputs/predictions/unified_6model_patient_predictions_v2.csv`.
All outputs saved exclusively under `analysis/experiments/paper1_v2_p0_p2_supplements/outputs/p2_local_recal/`.
"""
from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedShuffleSplit
from statsmodels.nonparametric.smoothers_lowess import lowess

SUPP_ROOT = Path(os.environ.get("BUS_SUPP_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(SUPP_ROOT))
from common_p0_p2 import (  # noqa: E402
    PROJECT,
    SEED,
    SUPP_OUT,
    V2_OUT,
    fit_slope_damped,
)

V2_UNI = V2_OUT / "predictions/unified_6model_patient_predictions_v2.csv"
V2_STATS = V2_OUT / "v2_stats_summary.json"
OUT_DIR = SUPP_OUT / "p2_local_recal"

N_REPEATS = 200
PRIMARY_6 = [
    ("resnet50_frozen", "ResNet-50"),
    ("effnetb0_frozen", "EfficientNet-B0"),
    ("usfm_lp", "USFM-LP"),
    ("usfm_lora", "USFM-LoRA"),
    ("usfmae_lp", "USF-MAE-LP"),
    ("usfmae_lora", "USF-MAE-LoRA"),
]
SPOTCHECK_METHODS = ("DevLocked_Temp", "DevLocked_Platt", "Local_Platt_2DOF")


def calc_ici(y: np.ndarray, p: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y_f = np.asarray(y, dtype=np.float64)
    if np.std(p_c) < 1e-12:
        return float(abs(y_f.mean() - p_c.mean()))
    sm = lowess(y_f, p_c, frac=0.75, it=0, return_sorted=False)
    sm = np.clip(sm, 0.0, 1.0)
    return float(np.mean(np.abs(p_c - sm)))


def fit_citl_exact(y: np.ndarray, offset_logits: np.ndarray) -> float:
    y_f = np.asarray(y, dtype=np.float64)
    off = np.asarray(offset_logits, dtype=np.float64)
    target = float(y_f.mean())

    def fn(a: float) -> float:
        return float(expit(np.clip(a + off, -40.0, 40.0)).mean()) - target

    lo, hi = -30.0, 30.0
    while fn(lo) > 0:
        lo *= 2.0
    while fn(hi) < 0:
        hi *= 2.0
    return float(brentq(fn, lo, hi, xtol=1e-10, maxiter=200))


def fit_local_temp(y: np.ndarray, logits: np.ndarray) -> float:
    y_f = np.asarray(y, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)

    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        u = np.clip(z / t, -40.0, 40.0)
        return float(np.mean(np.logaddexp(0.0, u) - y_f * u)) + 1e-4 * float(log_t[0] ** 2)

    res = minimize(nll, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-2.5, 2.5)])
    return float(np.exp(res.x[0]))


def fit_local_platt(y: np.ndarray, logits: np.ndarray, l2: float = 0.05) -> tuple[float, float]:
    """Slightly Firth/L2-stabilized 2-DOF logistic recalibration safe down to n_cal=20."""
    y_f = np.asarray(y, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)

    def nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        u = np.clip(a + b * z, -40.0, 40.0)
        reg = (l2 / len(y_f)) * (a * a + (b - 1.0) ** 2)
        return float(np.mean(np.logaddexp(0.0, u) - y_f * u)) + reg

    res = minimize(nll, x0=np.array([0.0, 1.0]), method="L-BFGS-B", bounds=[(-15.0, 15.0), (0.05, 10.0)])
    return float(res.x[0]), float(res.x[1])


def evaluate_cohort(
    cohort_name: str,
    df_c: pd.DataFrame,
    temp_T_map: dict[str, float],
    n_cal_grid: list[int],
) -> tuple[list[dict], list[dict], list[dict]]:
    y_col = "malignancy_gt" if "malignancy_gt" in df_c.columns else "label"
    y_all = df_c[y_col].to_numpy(dtype=int)
    n_tot = len(y_all)
    summary_rows: list[dict] = []
    raw_rows: list[dict] = []
    spotcheck_rows: list[dict] = []

    for mk, ml in PRIMARY_6:
        z_raw = df_c[f"logit_{mk}"].to_numpy(dtype=np.float64)
        p_dev_temp = df_c[f"prob_temp_locked_{mk}"].to_numpy(dtype=np.float64)
        platt_col = f"prob_platt_oof_{mk}" if f"prob_platt_oof_{mk}" in df_c.columns else f"prob_platt_locked_{mk}"
        p_dev_platt = df_c[platt_col].to_numpy(dtype=np.float64)
        t_dev = float(temp_T_map[mk])
        z_dev_temp = z_raw / t_dev

        for n_cal in n_cal_grid:
            if n_tot - n_cal < 60:
                continue
            sss = StratifiedShuffleSplit(n_splits=N_REPEATS, train_size=n_cal, random_state=SEED + n_cal)
            metrics_by_method: dict[str, dict[str, list[float]]] = {
                m: {"ici": [], "brier": [], "abs_citl": [], "slope": []}
                for m in ["DevLocked_Temp", "DevLocked_Platt", "Local_InterceptOnly", "Local_Temp", "Local_Platt_2DOF"]
            }

            for rep, (cal_idx, te_idx) in enumerate(sss.split(np.zeros(n_tot), y_all)):
                y_cal, y_te = y_all[cal_idx], y_all[te_idx]
                z_cal_raw, z_te_raw = z_raw[cal_idx], z_raw[te_idx]
                z_cal_t, z_te_t = z_dev_temp[cal_idx], z_dev_temp[te_idx]

                # 1-2. Dev-locked baselines evaluated on exact same held-out split
                preds = {
                    "DevLocked_Temp": p_dev_temp[te_idx],
                    "DevLocked_Platt": p_dev_platt[te_idx],
                }
                # 3. Local Intercept-only on dev-locked temperature-scaled logits
                a_int = fit_citl_exact(y_cal, z_cal_t)
                preds["Local_InterceptOnly"] = expit(np.clip(a_int + z_te_t, -40.0, 40.0))

                # 4. Local Temperature Scaling
                t_loc = fit_local_temp(y_cal, z_cal_raw)
                preds["Local_Temp"] = expit(np.clip(z_te_raw / t_loc, -40.0, 40.0))

                # 5. Local 2-DOF Platt (weakly regularized)
                a_p, b_p = fit_local_platt(y_cal, z_cal_raw, l2=0.05)
                preds["Local_Platt_2DOF"] = expit(np.clip(a_p + b_p * z_te_raw, -40.0, 40.0))

                for mname, p_te in preds.items():
                    p_clip = np.clip(p_te, 1e-6, 1.0 - 1e-6)
                    ici_v = calc_ici(y_te, p_te)
                    brier_v = float(brier_score_loss(y_te, p_clip))
                    z_p = np.log(p_clip / (1.0 - p_clip))
                    citl_v = fit_citl_exact(y_te, z_p)
                    slope_v = fit_slope_damped(y_te, p_clip)
                    metrics_by_method[mname]["ici"].append(ici_v)
                    metrics_by_method[mname]["brier"].append(brier_v)
                    metrics_by_method[mname]["abs_citl"].append(abs(citl_v))
                    metrics_by_method[mname]["slope"].append(slope_v)

                    if n_cal == 50 and rep == 0 and mname in SPOTCHECK_METHODS:
                        spotcheck_rows.append({
                            "cohort": cohort_name,
                            "n_cal": 50,
                            "rep": 0,
                            "seed": SEED + 50,
                            "model_key": mk,
                            "model_label": ml,
                            "method": mname,
                            "n_test": int(len(y_te)),
                            "y_te": y_te.astype(int).tolist(),
                            "p_te": p_clip.astype(float).tolist(),
                            "citl": float(citl_v),
                            "slope": float(slope_v),
                            "brier": float(brier_v),
                            "py_citl": float(citl_v),
                            "py_slope": float(slope_v),
                            "py_brier": float(brier_v),
                        })

            dev_t_arr = np.asarray(metrics_by_method["DevLocked_Temp"]["ici"])
            dev_p_arr = np.asarray(metrics_by_method["DevLocked_Platt"]["ici"])
            best_dev_arr = np.minimum(dev_t_arr, dev_p_arr)

            for mname, d in metrics_by_method.items():
                ici_arr = np.asarray(d["ici"])
                br_arr = np.asarray(d["brier"])
                ac_arr = np.asarray(d["abs_citl"])
                sl_arr = np.asarray(d["slope"])
                row = {
                    "cohort": cohort_name,
                    "n_total": n_tot,
                    "n_cal": n_cal,
                    "n_test_heldout": n_tot - n_cal,
                    "n_repeats": N_REPEATS,
                    "model_key": mk,
                    "model_label": ml,
                    "method": mname,
                    "ici_median": float(np.median(ici_arr)),
                    "ici_q25": float(np.percentile(ici_arr, 25)),
                    "ici_q75": float(np.percentile(ici_arr, 75)),
                    "ici_mean": float(np.mean(ici_arr)),
                    "brier_median": float(np.median(br_arr)),
                    "abs_citl_median": float(np.median(ac_arr)),
                    "prob_beats_dev_temp": float(np.mean(ici_arr < dev_t_arr)),
                    "prob_beats_dev_platt": float(np.mean(ici_arr < dev_p_arr)),
                    "prob_beats_best_dev": float(np.mean(ici_arr < best_dev_arr)),
                    "median_delta_ici_vs_dev_temp": float(np.median(ici_arr - dev_t_arr)),
                    "median_delta_ici_vs_dev_platt": float(np.median(ici_arr - dev_p_arr)),
                    "slope_median": float(np.median(sl_arr)),
                }
                summary_rows.append(row)
                raw_rows.append({"cohort": cohort_name, "n_cal": n_cal, "model_key": mk, "method": mname, "ici_median": row["ici_median"]})

    return summary_rows, raw_rows, spotcheck_rows


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    uni = pd.read_csv(V2_UNI)
    uni = uni[uni["cohort"].isin(["BrEaST", "BUSI-WHU"])].copy().reset_index(drop=True)
    stats = json.loads(V2_STATS.read_text(encoding="utf-8"))
    temp_T_map = {
        r["model_key"]: float(r["temp_T"])
        for r in stats["six_model_four_cohort_benchmark"]
        if r["cohort"] == "BUS-BRA" and r["is_primary_6"]
    }

    all_summary: list[dict] = []
    all_spotchecks: list[dict] = []

    # BrEaST (n=252 -> n_cal up to 100 leaving 152 held-out test patients -> 150 rows)
    s_br, _, sc_br = evaluate_cohort("BrEaST", uni[uni["cohort"] == "BrEaST"].reset_index(drop=True), temp_T_map, [20, 30, 50, 75, 100])
    all_summary.extend(s_br)
    all_spotchecks.extend(sc_br)

    # BUSI-WHU (n=816 -> n_cal up to 150 leaving >=666 held-out test patients -> 180 rows)
    s_whu, _, sc_whu = evaluate_cohort("BUSI-WHU", uni[uni["cohort"] == "BUSI-WHU"].reset_index(drop=True), temp_T_map, [20, 30, 50, 75, 100, 150])
    all_summary.extend(s_whu)
    all_spotchecks.extend(sc_whu)

    # Pure-Public External Cohort 4: BUSI_Cairo (n=629 -> n_cal up to 150 -> 180 rows)
    busi_pred_p = SUPP_OUT / "p0_4_fifth_cohort/busi_6model_predictions.csv"
    if busi_pred_p.is_file():
        busi_df = pd.read_csv(busi_pred_p)
        s_busi, _, sc_busi = evaluate_cohort("BUSI_Cairo", busi_df, temp_T_map, [20, 30, 50, 75, 100, 150])
        all_summary.extend(s_busi)
        all_spotchecks.extend(sc_busi)

    df_out = pd.DataFrame(all_summary)
    assert set(df_out["cohort"].unique()).issubset({"BrEaST", "BUSI-WHU", "BUSI_Cairo"}), "Unexpected cohort in P2-6 output!"
    df_out.to_csv(OUT_DIR / "p2_local_recalibration_learning_curve.csv", index=False)

    # Concise cross-model aggregate table by (cohort, n_cal, method)
    agg = (
        df_out.groupby(["cohort", "n_cal", "method"], as_index=False)
        .agg(
            mean_across_6m_ici_median=("ici_median", "mean"),
            max_across_6m_ici_median=("ici_median", "max"),
            mean_abs_citl=("abs_citl_median", "mean"),
            mean_slope_median=("slope_median", "mean"),
            mean_prob_beats_dev_temp=("prob_beats_dev_temp", "mean"),
            mean_prob_beats_dev_platt=("prob_beats_dev_platt", "mean"),
        )
        .sort_values(["cohort", "n_cal", "mean_across_6m_ici_median"])
    )
    agg.to_csv(OUT_DIR / "p2_local_recal_aggregate_by_ncal.csv", index=False)

    (OUT_DIR / "p2_calib_spotcheck_vectors.json").write_text(
        json.dumps({"seed": SEED + 50, "n_cal": 50, "rep": 0, "vectors": all_spotchecks}, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    (OUT_DIR / "p2_local_recal_summary.json").write_text(
        json.dumps(
            {
                "elapsed_sec": round(time.time() - t0, 2),
                "n_repeats": N_REPEATS,
                "n_rows_learning_curve": int(len(df_out)),
                "n_spotcheck_vectors": int(len(all_spotchecks)),
                "cohorts": sorted(df_out["cohort"].unique().tolist()),
                "aggregate": agg.to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[P2-6] Completed local recalibration learning curve in {time.time()-t0:.1f}s ({len(df_out)} rows, {len(all_spotchecks)} spotcheck vectors)", flush=True)
    for cn in df_out["cohort"].unique():
        print(f"\n=== {cn} (Mean across 6 models of median held-out ICI) ===")
        sub = agg[agg["cohort"] == cn]
        piv = sub.pivot(index="n_cal", columns="method", values="mean_across_6m_ici_median")
        print(piv.round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
