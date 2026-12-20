#!/usr/bin/env python3
"""One-command standalone reproduction of Table 2, Table 3A/3B, Table S2, Table S10,
and Table S11 directly from the bundled case-level prediction CSVs.
Requires only: numpy, pandas, scipy, scikit-learn.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import beta as beta_dist, norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "reproduced_outputs"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY_6 = [
    ("resnet50_frozen", "ResNet-50"),
    ("effnetb0_frozen", "EfficientNet-B0"),
    ("usfm_lp", "USFM-LP"),
    ("usfm_lora", "USFM-LoRA"),
    ("usfmae_lp", "USF-MAE-LP"),
    ("usfmae_lora", "USF-MAE-LoRA"),
]


def compare_matrix(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    return (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :])


def paired_delong(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> tuple[float, float, float, float]:
    m1 = compare_matrix(s1[y == 1], s1[y == 0])
    m2 = compare_matrix(s2[y == 1], s2[y == 0])
    dm = m1 - m2
    delta = float(dm.mean())
    v = float(dm.mean(axis=1).var(ddof=1) / dm.shape[0] + dm.mean(axis=0).var(ddof=1) / dm.shape[1])
    se = float(np.sqrt(max(v, 0.0)))
    p = float(2.0 * norm.sf(abs(delta) / se)) if se > 0 else (1.0 if delta == 0 else 0.0)
    return float(m1.mean()), float(m2.mean()), delta, p


def holm(pvals: list[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    idx = np.argsort(p)
    q = np.minimum(1.0, np.maximum.accumulate(p[idx] * np.arange(len(idx), 0, -1)))
    return q[np.argsort(idx)]


def clopper_pearson(k: int, n: int) -> tuple[float, float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return k / n, lo, hi


def main() -> int:
    locks = json.loads((DATA / "busbra_oof_parameter_locks_v32.json").read_text(encoding="utf-8"))
    bus = pd.read_csv(DATA / "case_ledger_busbra_n1064.csv")
    br = pd.read_csv(DATA / "case_ledger_breast_n252.csv")
    whu = pd.read_csv(DATA / "case_ledger_busi_whu_n816.csv")
    cairo_all = pd.read_csv(DATA / "case_ledger_busi_cairo_n629_and_dedup497.csv")
    cairo = cairo_all[cairo_all["is_primary_dedup497"] == 1].reset_index(drop=True)
    uclm = pd.read_csv(DATA / "case_ledger_bus_uclm_n41_36patients.csv")

    # 1. Table 2 point AUROCs & WHU Holm-5
    t2_rows = []
    for cname, df in [("BUS-BRA", bus), ("BrEaST", br), ("BUSI-WHU", whu), ("BUSI_Cairo_dedup497", cairo), ("BUS_UCLM_2025", uclm)]:
        y = df["label"].to_numpy(int)
        z_r50 = df["logit_resnet50_frozen"].to_numpy(float)
        p_whu = []
        c_rows = []
        for mk, ml in PRIMARY_6:
            z = df[f"logit_{mk}"].to_numpy(float)
            auc = float(roc_auc_score(y, z))
            if mk == "resnet50_frozen":
                delta, p = 0.0, 1.0
            else:
                _, _, delta, p = paired_delong(y, z, z_r50)
                if cname == "BUSI-WHU":
                    p_whu.append(p)
            c_rows.append({"cohort": cname, "n": len(y), "model_key": mk, "model": ml, "auroc": auc,
                           "delta_vs_r50": delta, "p_delong_vs_r50": None if cname == "BUS_UCLM_2025" else p,
                           "p_holm5_whu": None})
        if cname == "BUSI-WHU":
            q5 = holm(p_whu)
            for i, q in enumerate(q5, start=1):
                c_rows[i]["p_holm5_whu"] = float(q)
        t2_rows.extend(c_rows)
    pd.DataFrame(t2_rows).to_csv(OUT / "reproduced_table2_aurocs.csv", index=False)

    # 2. Table 3A, Table 3B, Table S2: BrEaST 5 analysis sets & pair-count decomposition
    subsets = [
        ("overall_n252", np.ones(len(br), dtype=bool)),
        ("excl_12_postbiopsy_b3_n240", br["subset_excl12_n240"].to_numpy(int) == 1),
        ("all_biopsy_n197", br["subset_biopsy_n197"].to_numpy(int) == 1),
        ("prebiopsy_4a5_n185", br["subset_prebiopsy_4a5_n185"].to_numpy(int) == 1),
        ("birads4_n139", br["subset_birads4_n139"].to_numpy(int) == 1),
    ]
    t3_rows = []
    for sid, mask in subsets:
        sub = br.loc[mask].reset_index(drop=True)
        y = sub["label"].to_numpy(int)
        s_ord = sub["birads_ordinal_6level"].to_numpy(float)
        s_int = sub["birads_collapsed_integer"].to_numpy(float)
        has_int = s_int.max() > s_int.min()
        po_list, pi_list, cur = [], [], []
        for mk, ml in PRIMARY_6:
            z = sub[f"logit_{mk}"].to_numpy(float)
            a_ai, a_ord, d_ord, p_ord = paired_delong(y, z, s_ord)
            po_list.append(p_ord)
            if has_int:
                _, a_int, d_int, p_int = paired_delong(y, z, s_int)
                pi_list.append(p_int)
            else:
                a_int, d_int, p_int = 0.5, None, None
            cur.append({
                "subset_id": sid, "n": len(y), "model_key": mk, "model": ml,
                "ai_auroc": a_ai, "ord_auroc": a_ord, "int_auroc": a_int,
                "delta_ai_minus_ord": d_ord, "p_delong_vs_ord": p_ord,
                "delta_ai_minus_int": d_int, "p_delong_vs_int": p_int,
            })
        qo = holm(po_list)
        qi = holm(pi_list) if has_int else [None] * 6
        for i, row in enumerate(cur):
            row["p_holm6_vs_ord"] = float(qo[i])
            row["p_holm6_vs_int"] = float(qi[i]) if qi[i] is not None else None
        t3_rows.extend(cur)
    pd.DataFrame(t3_rows).to_csv(OUT / "reproduced_table3_and_S2_breast_5subsets.csv", index=False)

    # 3. Exact pair-count decomposition on BrEaST n = 252
    y252 = br["label"].to_numpy(int)
    mo = compare_matrix(br.loc[y252 == 1, "birads_ordinal_6level"].to_numpy(float), br.loc[y252 == 0, "birads_ordinal_6level"].to_numpy(float))
    mg = compare_matrix(br.loc[y252 == 1, "birads_collapsed_integer"].to_numpy(float), br.loc[y252 == 0, "birads_collapsed_integer"].to_numpy(float))
    new_ties = (mg == 0.5) & (mo != 0.5)
    n_conc = int((mo[new_ties] == 1.0).sum())
    n_disc = int((mo[new_ties] == 0.0).sum())
    assert n_conc == 3681 and n_disc == 166 and (n_conc + n_disc) == 3847
    assert abs(float((mg - mo).mean()) - (-(n_conc - n_disc) / (2.0 * mo.size))) < 1e-15

    # 4. BI-RADS 4 2% DCA & R1/R2 dual-denominator downgrade (Table S11)
    sub4 = br[br["subset_birads4_n139"] == 1].reset_index(drop=True)
    y4 = sub4["label"].to_numpy(int)
    w2 = 0.02 / 0.98
    nb_all = float((y4.sum() - (1 - y4).sum() * w2) / len(y4))
    dca_rows, down_rows = [], []
    for mk, ml in PRIMARY_6:
        for cal, col in [("Temperature", f"prob_temp_locked_{mk}"), ("Platt", f"prob_platt_oof_{mk}")]:
            p = sub4[col].to_numpy(float)
            sp = int(((p < 0.02) & (y4 == 0)).sum())
            ms = int(((p < 0.02) & (y4 == 1)).sum())
            nb = float(((y4.sum() - ms) - ((1 - y4).sum() - sp) * w2) / len(y4))
            dca_rows.append({"calibration": cal, "model_key": mk, "benign_spared": sp, "cancers_missed": ms, "nb": nb, "delta_nb": nb - nb_all})
        thr = float(locks["models"][mk]["ruleout_R1_platt_thr"])
        ppl = sub4[f"prob_platt_oof_{mk}"].to_numpy(float)
        for rname, dm in [("R1_unconstrained_BI4", ppl < thr), ("R2_4a_constrained", (sub4["birads_detailed_str"] == "4a").to_numpy() & (ppl < thr))]:
            nd, ms, sp = int(dm.sum()), int((dm & (y4 == 1)).sum()), int((dm & (y4 == 0)).sum())
            r1, lo1, hi1 = clopper_pearson(ms, nd) if nd > 0 else (None, None, None)
            r2, lo2, hi2 = clopper_pearson(ms, 58)
            down_rows.append({"model_key": mk, "rule": rname, "downgraded_n": nd, "cancers_missed": ms, "benign_spared": sp,
                              "denom1_rate": r1, "denom1_lo": lo1, "denom1_hi": hi1, "denom2_rate": r2, "denom2_lo": lo2, "denom2_hi": hi2})
    pd.DataFrame(dca_rows).to_csv(OUT / "reproduced_tableS11_dca2pct.csv", index=False)
    pd.DataFrame(down_rows).to_csv(OUT / "reproduced_tableS11_downgrade.csv", index=False)

    # 5. Cross-check against reference tables if present
    ref_dir = ROOT / "reference_tables"
    if ref_dir.is_dir():
        ref_t2 = pd.read_csv(ref_dir / "v32_table_02_pure_public.csv")
        m2 = pd.DataFrame(t2_rows).merge(ref_t2, on=["cohort", "model_key"], suffixes=("_rep", "_ref"))
        assert float(np.max(np.abs(m2["auroc_rep"] - m2["auroc_ref"]))) < 1e-12
        ref_t3 = pd.read_csv(ref_dir / "v32_breast_5subsets_dual_holm6.csv")
        m3 = pd.DataFrame(t3_rows).merge(ref_t3, on=["subset_id", "model_key"], suffixes=("_rep", "_ref"))
        assert float(np.max(np.abs(m3["ai_auroc_rep"] - m3["ai_auroc_ref"]))) < 1e-12
        assert float(np.max(np.abs(m3["p_holm6_vs_ord_rep"] - m3["p_holm6_vs_ord_ref"]))) < 1e-12
        m3i = m3[m3["p_holm6_vs_int_ref"].notna()]
        assert float(np.max(np.abs(m3i["p_holm6_vs_int_rep"] - m3i["p_holm6_vs_int_ref"]))) < 1e-12
        ref_dca = pd.read_csv(ref_dir / "v32_birads4_dca_2pct.csv")
        md = pd.DataFrame(dca_rows).merge(ref_dca, on=["calibration", "model_key"])
        assert float(np.max(np.abs(md["delta_nb"] - md["delta_nb_vs_biopsy_all"]))) < 1e-12
        print("[PASS] Compared AUROC, Holm P-value and 2% incremental net-benefit fields match the reference values to <1e-12.")
    else:
        print("[PASS] Standalone reproduction completed in", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
