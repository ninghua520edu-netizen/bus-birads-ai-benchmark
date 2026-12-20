"""Classification metrics: AUC, bootstrap CI, Brier, calibration, optional DeLong.

All functions take real arrays. Never invent paper numbers — call these after
a real training / inference run.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from src.seed import SEED


def auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = SEED,
) -> dict[str, float]:
    """Bootstrap percentile CI for ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = auc_score(y_true, y_prob)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        boots.append(float(roc_auc_score(yt, yp)))
    if not boots:
        return {"auc": point, "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": 0}
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return {"auc": point, "ci_low": lo, "ci_high": hi, "n_boot": len(boots)}


def brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(brier_score_loss(np.asarray(y_true).astype(int), np.asarray(y_prob).astype(float)))


def calibration_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Reliability diagram bin stats (no plotting)."""
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centers, frac_pos, mean_pred, counts = [], [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            m = (y_prob >= lo) & (y_prob <= hi)
        else:
            m = (y_prob >= lo) & (y_prob < hi)
        if m.sum() == 0:
            continue
        centers.append(0.5 * (lo + hi))
        frac_pos.append(float(y_true[m].mean()))
        mean_pred.append(float(y_prob[m].mean()))
        counts.append(int(m.sum()))
    ece = 0.0
    n = len(y_true)
    for fp, mp, c in zip(frac_pos, mean_pred, counts):
        ece += (c / n) * abs(fp - mp)
    return {
        "bin_centers": centers,
        "frac_positives": frac_pos,
        "mean_predicted": mean_pred,
        "counts": counts,
        "ece": float(ece),
    }


def binary_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_hat = (np.asarray(y_prob) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    return {
        "threshold": float(thr),
        "accuracy": float(accuracy_score(y_true, y_hat)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(np.asarray(y_true).astype(int), np.asarray(y_prob).astype(float))
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def delong_roc_test(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
) -> dict[str, float]:
    """Approximate DeLong test for paired AUCs (Hanley-McNeil / DeLong 1988).

    Returns z, p_value, auc_a, auc_b. Pure NumPy implementation for two continuous
    scores on the same labels. If scipy is unavailable for p-value, returns nan p.
    """
    y = np.asarray(y_true).astype(int)
    a = np.asarray(prob_a).astype(float)
    b = np.asarray(prob_b).astype(float)
    auc_a = auc_score(y, a)
    auc_b = auc_score(y, b)

    # Structural components
    pos = a[y == 1]
    neg = a[y == 0]
    pos_b = b[y == 1]
    neg_b = b[y == 0]
    n1, n0 = len(pos), len(neg)
    if n1 < 1 or n0 < 1:
        return {"auc_a": auc_a, "auc_b": auc_b, "z": float("nan"), "p_value": float("nan")}

    def _v10_v01(pos_s, neg_s):
        # V10[i] = mean_j 1{pos_i > neg_j} + 0.5 1{eq}
        # V01[j] = mean_i ...
        v10 = np.empty(len(pos_s))
        for i, p in enumerate(pos_s):
            v10[i] = (np.sum(p > neg_s) + 0.5 * np.sum(p == neg_s)) / len(neg_s)
        v01 = np.empty(len(neg_s))
        for j, n in enumerate(neg_s):
            v01[j] = (np.sum(pos_s > n) + 0.5 * np.sum(pos_s == n)) / len(pos_s)
        return v10, v01

    v10_a, v01_a = _v10_v01(pos, neg)
    v10_b, v01_b = _v10_v01(pos_b, neg_b)
    # Covariance of AUCs
    s10_aa = np.cov(v10_a, ddof=1) if n1 > 1 else 0.0
    s10_bb = np.cov(v10_b, ddof=1) if n1 > 1 else 0.0
    s10_ab = np.cov(v10_a, v10_b, ddof=1)[0, 1] if n1 > 1 else 0.0
    s01_aa = np.cov(v01_a, ddof=1) if n0 > 1 else 0.0
    s01_bb = np.cov(v01_b, ddof=1) if n0 > 1 else 0.0
    s01_ab = np.cov(v01_a, v01_b, ddof=1)[0, 1] if n0 > 1 else 0.0

    var_a = s10_aa / n1 + s01_aa / n0
    var_b = s10_bb / n1 + s01_bb / n0
    cov_ab = s10_ab / n1 + s01_ab / n0
    var_diff = var_a + var_b - 2 * cov_ab
    if var_diff <= 0:
        z = 0.0
    else:
        z = (auc_a - auc_b) / np.sqrt(var_diff)
    try:
        from scipy.stats import norm

        p = float(2 * (1 - norm.cdf(abs(z))))
    except ImportError:
        # erfc fallback
        p = float(2 * (1 - 0.5 * (1 + np.math.erf(abs(z) / np.sqrt(2)))))  # type: ignore
        # numpy has erf
        from math import erf

        p = float(2 * (1 - 0.5 * (1 + erf(abs(z) / np.sqrt(2)))))
    return {"auc_a": float(auc_a), "auc_b": float(auc_b), "z": float(z), "p_value": p}


def summarize_predictions(y_true: np.ndarray, y_prob: np.ndarray, thr: float | None = None) -> dict[str, Any]:
    """Bundle AUC(+CI), Brier, ECE, and threshold metrics. No fabricated values."""
    ci = bootstrap_auc_ci(y_true, y_prob)
    thr = youden_threshold(y_true, y_prob) if thr is None else thr
    out: dict[str, Any] = {
        **ci,
        "brier": brier(y_true, y_prob),
        "ece": calibration_curve_data(y_true, y_prob)["ece"],
        **binary_at_threshold(y_true, y_prob, thr),
    }
    return out
