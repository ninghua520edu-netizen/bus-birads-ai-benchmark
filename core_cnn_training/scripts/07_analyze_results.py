#!/usr/bin/env python3
"""Aggregate REAL run outputs into metrics tables + figures. Usage: 07_analyze_results.py <run_dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
from src.metrics import bootstrap_auc_ci, brier, calibration_curve_data, binary_at_threshold, youden_threshold, auc_score

run = Path(sys.argv[1]); O = run / "outputs"; F = run / "figures"; F.mkdir(exist_ok=True)
man = REPO / "data" / "manifests"
R = {}; rows = []

def preds(tag, split):
    fs = sorted((O / "cls" / tag).glob(f"fold*/preds_{split}.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None

def platt(v):
    lr = LogisticRegression(C=1e6, max_iter=1000)
    x = np.log(np.clip(v.prob, 1e-6, 1 - 1e-6) / (1 - np.clip(v.prob, 1e-6, 1 - 1e-6)))
    lr.fit(x.to_numpy().reshape(-1, 1), v.label.astype(int))
    return lambda p: lr.predict_proba(np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1))[:, 1]

def block(y, p, thr, cal):
    d = {**bootstrap_auc_ci(y, p), **binary_at_threshold(y, p, thr), "n": int(len(y)), "n_pos": int(np.sum(y)),
         "brier_raw": brier(y, p), "ece_raw": calibration_curve_data(y, p)["ece"]}
    pc = cal(np.asarray(p)); d["brier_cal"] = brier(y, pc); d["ece_cal"] = calibration_curve_data(y, pc)["ece"]
    return d

roc_data = {}
for model in ["resnet50", "efficientnet_b0"]:
    te, va = preds(model, "test"), preds(model, "valid")
    if te is None: continue
    thr = youden_threshold(va.label, va.prob); cal = platt(va)
    r = {"threshold_youden_busbra_valid": thr}
    r["per_fold_auc"] = {int(k): auc_score(g.label, g.prob) for k, g in te.groupby("fold")}
    a = np.array(list(r["per_fold_auc"].values())); r["fold_auc_mean"] = a.mean(); r["fold_auc_sd"] = a.std(ddof=1)
    r["internal_oof"] = block(te.label, te.prob, thr, cal)
    pt = te.groupby("patient_id").agg(label=("label", "max"), prob=("prob", "max"))
    r["internal_oof_patient_max"] = block(pt.label, pt.prob, thr, cal)
    roc_data[(model, "BUS-BRA OOF")] = (te.label, te.prob, cal(te.prob.to_numpy()))
    for ds in ["breast", "whu"]:
        f = O / "external" / model / ds / "preds_ensemble.csv"
        if not f.exists(): continue
        e = pd.read_csv(f); r[ds] = block(e.label, e.prob, thr, cal)
        roc_data[(model, ds)] = (e.label, e.prob, cal(e.prob.to_numpy()))
        if ds == "whu":
            pe = e.groupby("patient_id").agg(label=("label", "max"), prob=("prob", "mean"))
            r["whu_patient_mean"] = block(pe.label, pe.prob, thr, cal)
        if ds == "breast":
            m = pd.read_csv(man / "breast_external.csv")[["image_id", "verification"]]
            eb = e.merge(m, on="image_id"); eb = eb[eb.verification.astype(str).str.contains("biopsy", case=False)]
            r["breast_biopsy_subset"] = block(eb.label, eb.prob, thr, cal)
    R[model] = r
    for k, v in r.items():
        if isinstance(v, dict) and "auc" in v:
            rows.append({"model": model, "set": k, **{c: v[c] for c in ["n", "n_pos", "auc", "ci_low", "ci_high", "threshold", "sensitivity", "specificity", "brier_raw", "ece_raw", "brier_cal", "ece_cal"]}})

# ablation
abl = {}
for mode in ["whole", "bbox_roi", "gt_roi", "background"]:
    tag = "resnet50" if mode == "whole" else f"resnet50_{mode}"
    te = preds(tag, "test"); d = {}
    if te is not None and te.fold.nunique() > 0:
        d["busbra_oof"] = {**bootstrap_auc_ci(te.label, te.prob), "folds": int(te.fold.nunique()), "n": int(len(te))}
    f = O / "external" / tag / "breast" / "preds_ensemble.csv"
    if f.exists():
        e = pd.read_csv(f); d["breast"] = {**bootstrap_auc_ci(e.label, e.prob), "n": int(len(e))}
    abl[mode] = d or None
R["ablation_resnet50"] = abl
# birads
bi = {}
for p in sorted((O / "birads_compare").glob("*/*/summary.json")):
    bi[f"{p.parent.parent.name}/{p.parent.name}"] = json.loads(p.read_text())
R["birads"] = bi
(run / "results_summary.json").write_text(json.dumps(R, indent=2, default=float))
pd.DataFrame(rows).to_csv(run / "metrics_summary.csv", index=False)

# figures
names = {"BUS-BRA OOF": "BUS-BRA 5-fold OOF", "breast": "BrEaST (external)", "whu": "BUSI-WHU (external)"}
for model in ["resnet50", "efficientnet_b0"]:
    ks = [k for k in roc_data if k[0] == model]
    if not ks: continue
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for k in ks:
        y, p, pc = roc_data[k]; fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{names[k[1]]} AUC={auc_score(y, p):.3f}")
        c = calibration_curve_data(y, pc); ax[1].plot(c["mean_predicted"], c["frac_positives"], "o-", label=f"{names[k[1]]} ECE={c['ece']:.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title=f"ROC — {model}"); ax[0].legend(fontsize=8)
    ax[1].plot([0, 1], [0, 1], "k--", lw=.8); ax[1].set(xlabel="Predicted (Platt, fitted on BUS-BRA valid)", ylabel="Observed", title="Calibration"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(F / f"Fig_ROC_calibration_{model}.png", dpi=200); plt.close(fig)
labs, vals, los, his, cols = [], [], [], [], []
for mode, d in abl.items():
    for s, c in [("busbra_oof", "C0"), ("breast", "C1")]:
        if d and s in d:
            labs.append(f"{mode}\n{s}"); vals.append(d[s]["auc"]); los.append(d[s]["auc"] - d[s]["ci_low"]); his.append(d[s]["ci_high"] - d[s]["auc"]); cols.append(c)
if vals:
    fig, ax = plt.subplots(figsize=(10, 4.5)); ax.bar(range(len(vals)), vals, yerr=[los, his], color=cols, capsize=3)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=8); ax.set_ylim(0.4, 1.0); ax.axhline(.5, color="k", lw=.6, ls="--")
    ax.set_ylabel("AUC (95% bootstrap CI)"); ax.set_title("Shortcut ablation — ResNet50"); fig.tight_layout(); fig.savefig(F / "Fig_ablation_resnet50.png", dpi=200)
print(pd.DataFrame(rows).round(3).to_string()); print(json.dumps({"ablation": abl}, default=float, indent=1))
