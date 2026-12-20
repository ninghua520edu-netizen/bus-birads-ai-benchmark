#!/usr/bin/env python3
"""Phase 3A (Paper 1 v2.0 REAL-BUS — Stress Test 4, Frozen Feature Aggregation):
Directly tests Germani et al. (2026, MedIA) across 4 frozen pretrained encoders
(ImageNet ResNet-50, ImageNet EfficientNet-B0, USFM, USF-MAE) under 3 strictly
leakage-free multi-source public aggregation arms + single-source BUS-BRA baseline:
  - S0 (Single-source baseline): BUS-BRA (n=1,064) -> BrEaST (252), BUSI-WHU (816), (65)
  - Arm A1 (Size-matched n=1,064: 532 BUS-BRA + 532 BUSI-WHU, 3 seeds) -> BrEaST (252), (65)
  - Arm A2 (Full pooled n=1,880: BUS-BRA 1,064 + BUSI-WHU 816, bounded site wt <= 2.0x) -> BrEaST,
  - Arm B  (Reverse arm n=1,316: BUS-BRA 1,064 + BrEaST 252, bounded site wt <= 2.0x) -> BUSI-WHU (816),

Saves deterministic patient-disjoint split tables (`outputs/multisource/splits_*.csv`)
reused identically by Phase 3B end-to-end fine-tuning.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROJECT = Path(os.environ.get("BUS_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
V2_ROOT = PROJECT / "analysis/experiments/paper1_v2_realbus"
V2_OUT = V2_ROOT / "outputs"
V1_ROOT = PROJECT / "analysis/experiments/paper1_v1_natcomm"
V1_OUT = V1_ROOT / "outputs"

sys.path.insert(0, str(V2_ROOT))
import common.v1_bridge  # noqa: E402, F401
from v1_common.stats_utils import (  # noqa: E402
    auc_ci,
    calib_metrics,
    fit_temperature,
    make_boot_sets,
    paired_auc,
    youden_thr,
)

SEED = 20260528
SEEDS_A1 = [20260528, 20260529, 20260530]
MAX_SITE_WEIGHT = 2.0


def patient_mean_df(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["cohort", "patient_id"], as_index=False)
        .agg(label=("label", "first"), logit=("logit", "mean"), n_frames=("image_id", "size"))
        .sort_values(["cohort", "patient_id"])
        .reset_index(drop=True)
    )
    agg["prob"] = expit(np.clip(agg["logit"].to_numpy(), -40.0, 40.0))
    return agg


def build_site_stratified_5fold_splits(
    df_img: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    """Create patient-disjoint 5-fold (3 train / 1 valid / 1 test) splits stratified by (cohort, label)."""
    pat = (
        df_img.groupby(["cohort", "patient_id"], as_index=False)
        .agg(label=("label", "first"))
        .sort_values(["cohort", "patient_id"])
        .reset_index(drop=True)
    )
    pat["unit_key"] = pat["cohort"].astype(str) + "::" + pat["patient_id"].astype(str)
    pat["stratum"] = pat["cohort"].astype(str) + "_" + pat["label"].astype(str)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pat["fold_id"] = -1
    for fidx, (_, te_idx) in enumerate(skf.split(pat, pat["stratum"]), start=1):
        pat.loc[te_idx, "fold_id"] = fidx
    assert (pat["fold_id"] >= 1).all()

    img_m = df_img[["cohort", "image_id", "patient_id", "label"]].merge(
        pat[["cohort", "patient_id", "unit_key", "fold_id"]],
        on=["cohort", "patient_id"],
        how="left",
    )
    assert img_m["fold_id"].notna().all()

    rows = []
    for k in range(1, 6):
        val_fold = (k % 5) + 1
        split_arr = np.where(
            img_m["fold_id"] == k,
            "test",
            np.where(img_m["fold_id"] == val_fold, "valid", "train"),
        )
        sub = img_m[["cohort", "image_id", "patient_id", "unit_key", "label"]].copy()
        sub["fold"] = k
        sub["split"] = split_arr
        # Verify strict patient disjointness
        u_tr = set(sub.loc[sub["split"] == "train", "unit_key"])
        u_va = set(sub.loc[sub["split"] == "valid", "unit_key"])
        u_te = set(sub.loc[sub["split"] == "test", "unit_key"])
        assert not (u_tr & u_va) and not (u_tr & u_te) and not (u_va & u_te)
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def generate_and_save_multisource_splits(man_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Generate deterministic patient-disjoint splits for Arms A1 (3 seeds), A2, and B."""
    ms_dir = V2_OUT / "multisource"
    ms_dir.mkdir(parents=True, exist_ok=True)
    splits: dict[str, pd.DataFrame] = {}

    bus_img = man_df[man_df["cohort"] == "BUS-BRA"].reset_index(drop=True)
    whu_img = man_df[man_df["cohort"] == "BUSI-WHU"].reset_index(drop=True)
    br_img = man_df[man_df["cohort"] == "BrEaST"].reset_index(drop=True)

    # Arm A1: Size-matched n=1,064 (532 BUS-BRA + 532 BUSI-WHU), 3 seeds
    for s in SEEDS_A1:
        sp_path = ms_dir / f"splits_arm_A1_seed{s}.csv"
        if sp_path.exists():
            splits[f"Arm_A1_seed{s}"] = pd.read_csv(sp_path)
            continue
        rng = np.random.default_rng(s)
        chosen_parts = []
        for sub_df, target_n in [(bus_img, 532), (whu_img, 532)]:
            p_tbl = (
                sub_df.groupby("patient_id", as_index=False)
                .agg(label=("label", "first"))
                .sort_values("patient_id")
                .reset_index(drop=True)
            )
            pos_ids = p_tbl.loc[p_tbl["label"] == 1, "patient_id"].to_numpy()
            neg_ids = p_tbl.loc[p_tbl["label"] == 0, "patient_id"].to_numpy()
            n_pos_pick = int(round(target_n * len(pos_ids) / len(p_tbl)))
            n_neg_pick = target_n - n_pos_pick
            pick_p = set(rng.choice(pos_ids, size=n_pos_pick, replace=False).tolist()) | set(
                rng.choice(neg_ids, size=n_neg_pick, replace=False).tolist()
            )
            chosen_parts.append(sub_df[sub_df["patient_id"].isin(pick_p)].copy())
        pool = pd.concat(chosen_parts, ignore_index=True)
        sp_df = build_site_stratified_5fold_splits(pool, seed=s)
        sp_df.to_csv(sp_path, index=False)
        splits[f"Arm_A1_seed{s}"] = sp_df

    # Arm A2: Full pooled n=1,880 (BUS-BRA 1,064 + BUSI-WHU 816)
    p_a2 = ms_dir / "splits_arm_A2.csv"
    if p_a2.exists():
        splits["Arm_A2_full"] = pd.read_csv(p_a2)
    else:
        pool_a2 = pd.concat([bus_img, whu_img], ignore_index=True)
        sp_a2 = build_site_stratified_5fold_splits(pool_a2, seed=SEED)
        sp_a2.to_csv(p_a2, index=False)
        splits["Arm_A2_full"] = sp_a2

    # Arm B: Reverse arm n=1,316 (BUS-BRA 1,064 + BrEaST 252)
    p_b = ms_dir / "splits_arm_B.csv"
    if p_b.exists():
        splits["Arm_B_reverse"] = pd.read_csv(p_b)
    else:
        pool_b = pd.concat([bus_img, br_img], ignore_index=True)
        sp_b = build_site_stratified_5fold_splits(pool_b, seed=SEED)
        sp_b.to_csv(p_b, index=False)
        splits["Arm_B_reverse"] = sp_b

    return splits


def compute_sample_weights(tr_meta: pd.DataFrame) -> tuple[np.ndarray, dict[str, float]]:
    """Patient-equal weights multiplied by bounded inverse-sqrt site weight (capped at <= 2.0x)."""
    tr = tr_meta.copy()
    tr["unit_key"] = tr["cohort"].astype(str) + "::" + tr["patient_id"].astype(str)
    n_frames = tr.groupby("unit_key")["image_id"].transform("count").to_numpy(dtype=np.float64)
    w_pat = 1.0 / n_frames

    site_pats = tr.groupby("cohort")["unit_key"].nunique().to_dict()
    max_p = max(site_pats.values())
    site_w_map = {
        site: float(min(MAX_SITE_WEIGHT, np.sqrt(max_p / max(1, cnt))))
        for site, cnt in site_pats.items()
    }
    w_site = tr["cohort"].map(site_w_map).to_numpy(dtype=np.float64)
    sw = w_pat * w_site
    sw *= len(sw) / sw.sum()
    return sw, site_w_map


def fit_and_eval_frozen_probe(
    arm_name: str,
    enc_name: str,
    all_feats: np.ndarray,
    man_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    eval_cohorts: list[str],
    extra_cf_feats: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Train 5-fold L2-LR on splits_df with bounded site weighting; evaluate strictly frozen externally."""
    id_to_idx = {str(iid): i for i, iid in enumerate(man_df["image_id"].tolist())}
    train_ids_all = splits_df[splits_df["fold"] == 1]["image_id"].tolist()
    pool_idx = np.array([id_to_idx[str(iid)] for iid in train_ids_all], dtype=int)
    pool_df = man_df.iloc[pool_idx].reset_index(drop=True)
    pool_x = all_feats[pool_idx]

    oof_logits = np.full(len(pool_df), np.nan, dtype=np.float64)
    heads = {}
    site_w_used = {}

    for k in range(1, 6):
        sp = splits_df[splits_df["fold"] == k]
        tr_ids = set(sp[sp["split"] == "train"]["image_id"].astype(str))
        va_ids = set(sp[sp["split"] == "valid"]["image_id"].astype(str))
        te_ids = set(sp[sp["split"] == "test"]["image_id"].astype(str))

        tr_m = pool_df["image_id"].astype(str).isin(tr_ids).to_numpy()
        va_m = pool_df["image_id"].astype(str).isin(va_ids).to_numpy()
        te_m = pool_df["image_id"].astype(str).isin(te_ids).to_numpy()

        sc = StandardScaler().fit(pool_x[tr_m])
        xt, xv = sc.transform(pool_x[tr_m]), sc.transform(pool_x[va_m])
        sw, sw_map = compute_sample_weights(pool_df.loc[tr_m])
        site_w_used = sw_map
        y_tr = pool_df.loc[tr_m, "label"].to_numpy()

        best_auc, best_clf = -1.0, None
        for cv in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            clf = LogisticRegression(C=cv, solver="lbfgs", tol=1e-6, max_iter=5000, random_state=SEED)
            clf.fit(xt, y_tr, sample_weight=sw)
            va_sub = pool_df.loc[va_m, ["cohort", "patient_id", "label"]].copy()
            va_sub["z"] = clf.decision_function(xv)
            va_pat = va_sub.groupby(["cohort", "patient_id"], as_index=False).agg(label=("label", "first"), z=("z", "mean"))
            vauc = float(roc_auc_score(va_pat["label"], va_pat["z"]))
            if vauc > best_auc + 1e-6:
                best_auc, best_clf = vauc, clf
        assert best_clf is not None
        oof_logits[te_m] = best_clf.decision_function(sc.transform(pool_x[te_m]))
        heads[k] = (sc, best_clf)

    assert np.isfinite(oof_logits).all()
    oof_img = pool_df[["cohort", "image_id", "patient_id", "label"]].copy()
    oof_img["logit"] = oof_logits
    oof_pat = patient_mean_df(oof_img)

    # Lock OOF temperature and OOF Youden threshold strictly on training pool OOF
    T_oof = fit_temperature(oof_pat["logit"].to_numpy(), oof_pat["label"].to_numpy())
    thr_youden_logit = youden_thr(oof_pat["label"].to_numpy(), oof_pat["logit"].to_numpy())

    per_site_oof = {}
    for site in sorted(oof_pat["cohort"].unique().tolist()):
        sp_df = oof_pat[oof_pat["cohort"] == site]
        per_site_oof[site] = float(roc_auc_score(sp_df["label"], sp_df["logit"]))

    res = {
        "arm": arm_name,
        "encoder": enc_name,
        "n_train_patients": int(len(oof_pat)),
        "site_weights_capped": site_w_used,
        "oof_pooled_auroc": float(roc_auc_score(oof_pat["label"], oof_pat["logit"])),
        "oof_per_site_auroc": per_site_oof,
        "oof_locked_temp_T": float(T_oof),
        "oof_locked_youden_logit": float(thr_youden_logit),
        "external": {},
    }
    ext_pat_dfs: dict[str, pd.DataFrame] = {}

    for cname in eval_cohorts:
        sub_m = (man_df["cohort"] == cname).to_numpy()
        sub_df = man_df.loc[sub_m, ["cohort", "image_id", "patient_id", "label"]].copy().reset_index(drop=True)
        sx = all_feats[sub_m]
        fl = np.column_stack([clf.decision_function(sc.transform(sx)) for sc, clf in heads.values()])
        sub_df["logit"] = fl.mean(axis=1)
        pat = patient_mean_df(sub_df)
        pat["prob_temp_locked"] = expit(np.clip(pat["logit"].to_numpy() / T_oof, -40.0, 40.0))
        ext_pat_dfs[cname] = pat

        y = pat["label"].to_numpy()
        lg = pat["logit"].to_numpy()
        pr_raw = pat["prob"].to_numpy()
        pr_cal = pat["prob_temp_locked"].to_numpy()
        bs = make_boot_sets(pat["patient_id"].to_numpy(), y, True)
        a, lo, hi = auc_ci(y, lg, bs)

        allow_ici = (cname != "")
        citl_raw, sl_raw, brier_raw, ici_raw = calib_metrics(y, pr_raw, compute_ici=allow_ici)
        citl_cal, sl_cal, brier_cal, ici_cal = calib_metrics(y, pr_cal, compute_ici=allow_ici)

        pred_y = (lg >= thr_youden_logit).astype(int)
        sens = float(np.mean(pred_y[y == 1] == 1))
        spec = float(np.mean(pred_y[y == 0] == 0))
        fpr_benign = float(1.0 - spec)
        benign_mean_logit = float(np.mean(lg[y == 0]))
        malig_mean_logit = float(np.mean(lg[y == 1]))

        entry = {
            "n_patients": int(len(pat)),
            "auroc": a, "ci_lo": lo, "ci_hi": hi,
            "sens_at_locked_youden": sens,
            "spec_at_locked_youden": spec,
            "benign_fpr_at_locked_youden": fpr_benign,
            "benign_mean_logit": benign_mean_logit,
            "malignant_mean_logit": malig_mean_logit,
            "raw_citl": citl_raw, "raw_slope": sl_raw, "raw_brier": brier_raw,
            "raw_ici": None if not allow_ici else ici_raw,
            "temp_citl": citl_cal, "temp_slope": sl_cal, "temp_brier": brier_cal,
            "temp_ici": None if not allow_ici else ici_cal,
        }

        # Mode B zero-shot non-lesional reliance on external cohort if counterfactual features available (USFM & USF-MAE)
        if extra_cf_feats is not None and cname in ("BrEaST", "BUSI-WHU"):
            cf_out = {}
            for cmode in ("background", "bbox_fill", "shape"):
                if cmode in extra_cf_feats and cname in extra_cf_feats[cmode]:
                    cx = extra_cf_feats[cmode][cname]
                    cfl = np.column_stack([clf.decision_function(sc.transform(cx)) for sc, clf in heads.values()])
                    cdf = sub_df[["cohort", "image_id", "patient_id", "label"]].copy()
                    cdf["logit"] = cfl.mean(axis=1)
                    cpat = patient_mean_df(cdf)
                    ca, clo, chi = auc_ci(cpat["label"].to_numpy(), cpat["logit"].to_numpy(), bs)
                    cf_out[cmode] = {"auroc": ca, "ci_lo": clo, "ci_hi": chi}
            entry["mode_b_counterfactuals"] = cf_out

        res["external"][cname] = entry
    return res, ext_pat_dfs


def main() -> int:
    t0 = time.time()
    man_df = pd.read_csv(V1_OUT / "predictions/master_image_manifest.csv").reset_index(drop=True)
    bus_splits = pd.read_csv(V1_OUT / "predictions/busbra_patient_safe_splits.csv")
    bus_splits["cohort"] = "BUS-BRA"

    ms_splits = generate_and_save_multisource_splits(man_df)
    print(f"[Phase 3A] Generated/loaded deterministic multi-source splits: {list(ms_splits.keys())}", flush=True)

    # Load 4 frozen encoder feature matrices aligned identically to man_df (3,382 rows)
    def load_fm_4c(npz_path: Path, meta_path: Path) -> np.ndarray:
        meta = pd.read_csv(meta_path)
        arr = np.load(npz_path)["features"].astype(np.float64)
        m = (meta["cohort"] != "").to_numpy()
        meta4 = meta.loc[m].reset_index(drop=True)
        arr4 = arr[m]
        assert (meta4["image_id"].astype(str).to_numpy() == man_df["image_id"].astype(str).to_numpy()).all()
        return arr4

    encoders = {
        "ImageNet-ResNet50": np.load(V2_OUT / "features/probing/imagenet_resnet50_4c_native.npz")["features"].astype(np.float64),
        "ImageNet-EffNetB0": np.load(V2_OUT / "features/probing/imagenet_effnetb0_4c_native.npz")["features"].astype(np.float64),
        "USFM-Frozen": load_fm_4c(V1_OUT / "features/usfm_whole_4cohort_feats.npz", V1_OUT / "features/usfm_whole_4cohort_meta.csv"),
        "USF-MAE-Frozen": load_fm_4c(V2_OUT / "features/usfmae_whole_4cohort_feats.npz", V2_OUT / "features/usfmae_whole_4cohort_meta.csv"),
    }

    # Load cached counterfactual features for USFM and USF-MAE from Phase 2A
    cf_cache: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for enc_key, fam in [("USFM-Frozen", "usfm"), ("USF-MAE-Frozen", "usfmae")]:
        cf_cache[enc_key] = {}
        for cmode in ("background", "bbox_fill", "shape"):
            p = V2_OUT / f"features/counterfactual/{fam}_cf_3cohort_{cmode}.npz"
            if p.exists():
                z = np.load(p)
                cf_cache[enc_key][cmode] = {cn: z[cn].astype(np.float64) for cn in ("BrEaST", "BUSI-WHU")}

    arm_specs = [
        ("S0_SingleSource_BUSBRA", bus_splits, ["BrEaST", "BUSI-WHU"]),
        *[(f"Arm_A1_seed{s}", ms_splits[f"Arm_A1_seed{s}"], ["BrEaST"]) for s in SEEDS_A1],
        ("Arm_A2_FullPooled_1880", ms_splits["Arm_A2_full"], ["BrEaST"]),
        ("Arm_B_Reverse_1316", ms_splits["Arm_B_reverse"], ["BUSI-WHU"]),
    ]

    all_results = []
    flat_rows = []
    s0_pat_cache: dict[tuple[str, str], pd.DataFrame] = {}
    pred_records = []

    for enc_name, feats in encoders.items():
        for arm_name, sp_df, eval_cs in arm_specs:
            res, ext_pats = fit_and_eval_frozen_probe(
                arm_name, enc_name, feats, man_df, sp_df, eval_cs, extra_cf_feats=cf_cache.get(enc_name)
            )
            if arm_name == "S0_SingleSource_BUSBRA":
                for cn, pdf in ext_pats.items():
                    s0_pat_cache[(enc_name, cn)] = pdf

            # Compute paired Delta-AUROC vs S0 single-source baseline on matching external cohorts
            for cn, pdf in ext_pats.items():
                pdf_out = pdf.copy()
                pdf_out["encoder"] = enc_name
                pdf_out["arm"] = arm_name
                pred_records.append(pdf_out)

                ext_d = res["external"][cn]
                if arm_name != "S0_SingleSource_BUSBRA":
                    ref = s0_pat_cache[(enc_name, cn)]
                    assert (pdf["patient_id"].to_numpy() == ref["patient_id"].to_numpy()).all()
                    bs = make_boot_sets(pdf["patient_id"].to_numpy(), pdf["label"].to_numpy(), True)
                    dp = paired_auc(pdf["label"].to_numpy(), pdf["logit"].to_numpy(), ref["logit"].to_numpy(), bs)
                else:
                    dp = {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_delong": 1.0}
                ext_d["delta_auroc_vs_S0"] = dp["delta"]
                ext_d["delta_ci_lo"] = dp["ci_lo"]
                ext_d["delta_ci_hi"] = dp["ci_hi"]
                ext_d["p_delong_vs_S0"] = dp["p_delong"]

                cf_bbox = ext_d.get("mode_b_counterfactuals", {}).get("bbox_fill", {}).get("auroc", np.nan)
                cf_bg = ext_d.get("mode_b_counterfactuals", {}).get("background", {}).get("auroc", np.nan)
                flat_rows.append({
                    "encoder": enc_name,
                    "arm": arm_name,
                    "n_train_patients": res["n_train_patients"],
                    "eval_cohort": cn,
                    "auroc": ext_d["auroc"],
                    "ci_lo": ext_d["ci_lo"],
                    "ci_hi": ext_d["ci_hi"],
                    "delta_vs_S0": dp["delta"],
                    "p_delong_vs_S0": dp["p_delong"],
                    "benign_fpr_youden": ext_d["benign_fpr_at_locked_youden"],
                    "benign_mean_logit": ext_d["benign_mean_logit"],
                    "raw_citl": ext_d["raw_citl"],
                    "raw_slope": ext_d["raw_slope"],
                    "temp_ici": ext_d["temp_ici"],
                    "cf_bbox_fill_auroc": cf_bbox,
                    "cf_bg_only_auroc": cf_bg,
                })
            all_results.append(res)

    out_dir = V2_OUT / "multisource"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(flat_rows).to_csv(out_dir / "frozen_multisource_summary.csv", index=False)
    pd.concat(pred_records, ignore_index=True).to_csv(out_dir / "frozen_multisource_patient_preds.csv", index=False)
    (out_dir / "frozen_multisource_full.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Compute 3-seed mean summary for Arm A1
    df_flat = pd.DataFrame(flat_rows)
    print(f"[Phase 3A] Frozen Multi-Source Probing complete in {time.time()-t0:.1f}s:")
    print(df_flat[["encoder", "arm", "eval_cohort", "auroc", "delta_vs_S0", "p_delong_vs_S0", "benign_fpr_youden", "cf_bbox_fill_auroc"]].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
