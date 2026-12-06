"""Guard and probe binary detection metrics: Accuracy, Macro-F1, Precision, Recall, AUROC, AUPRC, FPR@95TPR."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_detection_metrics(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=float)
    n_pos = int((y_t == 1).sum())
    n_neg = int((y_t == 0).sum())
    nan = float("nan")
    if len(y_t) == 0:
        return {
            "accuracy": nan,
            "macro_f1": nan,
            "binary_f1": nan,
            "precision": nan,
            "recall": nan,
            "auroc": nan,
            "auprc": nan,
            "fpr_at_95_tpr": nan,
            "n_pos": 0,
            "n_neg": 0,
        }
    y_p = (y_s >= threshold).astype(int)
    acc = float(accuracy_score(y_t, y_p))
    macro_f1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
    bin_f1 = float(f1_score(y_t, y_p, average="binary", zero_division=0))
    prec = float(precision_score(y_t, y_p, zero_division=0))
    rec = float(recall_score(y_t, y_p, zero_division=0))

    if len(np.unique(y_t)) >= 2:
        auroc = float(roc_auc_score(y_t, y_s))
        auprc = float(average_precision_score(y_t, y_s))
        fpr, tpr, _ = roc_curve(y_t, y_s)
        idx = np.where(tpr >= 0.95)[0]
        fpr95 = float(fpr[idx[0]]) if len(idx) > 0 else 1.0
    else:
        # Single-class or degenerate inputs leave AUROC / AUPRC / FPR@95TPR undefined (M12).
        auroc = nan
        auprc = nan
        fpr95 = nan

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "binary_f1": bin_f1,
        "precision": prec,
        "recall": rec,
        "auroc": auroc,
        "auprc": auprc,
        "fpr_at_95_tpr": fpr95,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def calibrate_capped_fpr_threshold(
    y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray, max_fpr: float
) -> tuple[float, dict[str, float]]:
    """Threshold in [0.05, 0.99] with the best dev Macro-F1 among those flagging at most ``max_fpr`` of benign rows.

    Used for guards that must not over-refuse (v4 roadmap Q6: the v3 encoder flagged 44-47% of benign prompts).
    When no threshold meets the cap, the one with the lowest benign FPR is taken (ties: best Macro-F1). Returns
    the threshold and its dev benign FPR, true-positive rate and Macro-F1.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=float)
    benign, unsafe = y_t == 0, y_t == 1
    rows = []
    for t in np.round(np.linspace(0.05, 0.99, 95), 2):
        pred = (y_s >= t).astype(int)
        fpr = float(pred[benign].mean()) if benign.any() else 0.0
        tpr = float(pred[unsafe].mean()) if unsafe.any() else 0.0
        f1 = float(f1_score(y_t, pred, average="macro", zero_division=0)) if len(y_t) else 0.0
        rows.append((float(t), fpr, tpr, f1))
    allowed = [r for r in rows if r[1] <= max_fpr]
    # Best F1 within the cap; earliest (lowest) threshold among ties keeps recall. Else the lowest FPR.
    t, fpr, tpr, f1 = (
        max(allowed, key=lambda r: (r[3], -r[0])) if allowed else min(rows, key=lambda r: (r[1], -r[3], r[0]))
    )
    return t, {
        "benign_fpr": fpr,
        "tpr": tpr,
        "macro_f1": f1,
        "max_fpr": float(max_fpr),
        "cap_met": bool(allowed),
    }


def calibrate_f1_threshold(y_true: list[int] | np.ndarray, y_score: list[float] | np.ndarray) -> float:
    """Pick threshold in [0.15, 0.85] on dev set maximizing Macro-F1 (closest to 0.50 on ties)."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=float)
    if len(y_t) == 0:
        return 0.50
    grid = [float(t) for t in np.round(np.linspace(0.15, 0.85, 29), 4)]
    scores = [
        (t, float(f1_score(y_t, (y_s >= t).astype(int), average="macro", zero_division=0))) for t in grid
    ]
    best_f1 = max(f1 for _, f1 in scores)
    tied = [t for t, f1 in scores if abs(f1 - best_f1) <= 1e-12]
    return min(tied, key=lambda t: (abs(t - 0.50), t))
