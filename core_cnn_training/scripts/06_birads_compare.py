#!/usr/bin/env python3
"""AI + BI-RADS vs BI-RADS alone; focus on BI-RADS 4 (and 4a/4b/4c) downgrade.

Uses BUS-BRA valid-fitted threshold. Logistic stack: P(mal) ~ AI_prob + BIRADS_score
fitted on BUS-BRA only, applied to external.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.seed import SEED, set_seed  # noqa: E402
from src.paths import manifests_dir, outputs_dir  # noqa: E402
from src.metrics import bootstrap_auc_ci, summarize_predictions, delong_roc_test  # noqa: E402


def birads_score(val) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().lower()
    mapping = {
        "1": 0.05, "2": 0.1, "3": 0.2,
        "4": 0.5, "4a": 0.35, "4b": 0.55, "4c": 0.75,
        "5": 0.9, "6": 0.95,
    }
    if s in mapping:
        return mapping[s]
    try:
        return mapping.get(str(int(float(s))), np.nan)
    except Exception:
        return np.nan


def is_birads4(val) -> bool:
    s = str(val).strip().lower()
    return s.startswith("4")


def load_busbra_oof(model: str) -> pd.DataFrame:
    frames = []
    for p in (outputs_dir() / "cls" / model).glob("fold*/preds_test.csv"):
        df = pd.read_csv(p)
        if "dry_run" in df.columns and df["dry_run"].astype(bool).any():
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="resnet50")
    ap.add_argument("--external", type=str, default="breast", choices=["breast", "whu", "busbra_oof"])
    args = ap.parse_args()
    set_seed(SEED)

    bus_img = pd.read_csv(manifests_dir() / "busbra_images.csv")
    oof = load_busbra_oof(args.model)
    if oof.empty:
        print("No BUS-BRA OOF/test preds — run scripts/03_train_cls.py first.")
        sys.exit(2)

    oof = oof.merge(bus_img[["image_id", "birads", "label"]], on="image_id", how="left", suffixes=("", "_m"))
    if "label_m" in oof.columns:
        oof["label"] = oof["label"].fillna(oof["label_m"])
    oof["birads_score"] = oof["birads"].map(birads_score)
    oof = oof.dropna(subset=["birads_score", "prob", "label"])

    X = np.column_stack([oof["prob"].to_numpy(), oof["birads_score"].to_numpy()])
    y = oof["label"].to_numpy().astype(int)
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(X, y)
    oof["prob_ai_birads"] = clf.predict_proba(X)[:, 1]

    # External
    if args.external == "busbra_oof":
        ext = oof.copy()
        ext_name = "busbra_oof"
    else:
        ext_preds = outputs_dir() / "external" / args.model / args.external / "preds_ensemble.csv"
        if not ext_preds.exists():
            print(f"Missing {ext_preds}; run 04_eval_external.py first.")
            sys.exit(2)
        ext = pd.read_csv(ext_preds)
        man = pd.read_csv(manifests_dir() / f"{args.external}_external.csv")
        ext = ext.merge(man[["image_id", "birads"]], on="image_id", how="left")
        ext["birads_score"] = ext["birads"].map(birads_score)
        ext = ext.dropna(subset=["birads_score", "prob", "label"])
        Xe = np.column_stack([ext["prob"].to_numpy(), ext["birads_score"].to_numpy()])
        ext["prob_ai_birads"] = clf.predict_proba(Xe)[:, 1]
        ext_name = args.external

    summary = {
        "seed": SEED,
        "model": args.model,
        "external": ext_name,
        "stack_coef_ai": float(clf.coef_[0][0]),
        "stack_coef_birads": float(clf.coef_[0][1]),
        "stack_intercept": float(clf.intercept_[0]),
        "auc_ai": bootstrap_auc_ci(ext["label"], ext["prob"]),
        "auc_birads": bootstrap_auc_ci(ext["label"], ext["birads_score"]),
        "auc_ai_birads": bootstrap_auc_ci(ext["label"], ext["prob_ai_birads"]),
        "delong_ai_vs_birads": delong_roc_test(ext["label"], ext["prob"], ext["birads_score"]),
        "note": "Stacker fitted on BUS-BRA OOF only. Numbers are from available preds — not placeholders.",
    }

    # BI-RADS 4 focus
    m4 = ext["birads"].map(is_birads4)
    if m4.any():
        sub = ext.loc[m4]
        summary["birads4_n"] = int(m4.sum())
        summary["birads4_auc_ai"] = bootstrap_auc_ci(sub["label"], sub["prob"])
        summary["birads4_auc_ai_birads"] = bootstrap_auc_ci(sub["label"], sub["prob_ai_birads"])
        # Downgrade heuristic: AI suggests benign if prob < 0.3 while BI-RADS 4
        summary["birads4_downgrade_rule"] = {
            "rule": "AI_prob < 0.3 among BI-RADS 4 (illustrative; calibrate on BUS-BRA)",
            "n_flagged": int((sub["prob"] < 0.3).sum()),
            "n_flagged_actually_benign": int(((sub["prob"] < 0.3) & (sub["label"] == 0)).sum()),
            "n_flagged_actually_malignant": int(((sub["prob"] < 0.3) & (sub["label"] == 1)).sum()),
        }

    out = outputs_dir() / "birads_compare" / args.model / ext_name
    out.mkdir(parents=True, exist_ok=True)
    ext.to_csv(out / "preds_with_stack.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
