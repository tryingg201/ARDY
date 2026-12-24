"""Classification metrics, per-class reports, confidence intervals and paired tests.

Definitions (K classes, TP/FP/FN counted per class c):
    precision_c = TP_c / (TP_c + FP_c)
    recall_c    = TP_c / (TP_c + FN_c)
    F1_c        = 2 * precision_c * recall_c / (precision_c + recall_c)
    macro-X     = (1/K) * sum_c X_c        (every class counts equally)
    accuracy    = (1/N) * sum_i [y_hat_i == y_i]
Macro scores are the headline numbers because the classes are imbalanced
(e.g. Potato___healthy has 150 images, Tomato YLCV has 3207).
A class with no predictions gets precision 0 (zero_division=0) and is flagged.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, precision_recall_fscore_support)


def summary_metrics(y_true, y_pred, labels: list[str], probs: np.ndarray | None = None,
                    prob_labels: list[str] | None = None) -> dict:
    """Headline metrics. ``labels`` fixes which classes are averaged in macro scores."""
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 average=None, zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                    average="weighted", zero_division=0)
    present = s > 0
    out = {
        "n_images": int(len(y_true)),
        "n_classes": int(len(labels)),
        "n_classes_with_support": int(present.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "macro_precision": float(p[present].mean()) if present.any() else float("nan"),
        "macro_recall": float(r[present].mean()) if present.any() else float("nan"),
        "macro_f1": float(f[present].mean()) if present.any() else float("nan"),
        "weighted_f1": float(fw),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)) if len(set(y_true)) > 1 else float("nan"),
    }
    if probs is not None and prob_labels is not None:
        idx = {c: i for i, c in enumerate(prob_labels)}
        if all(t in idx for t in y_true):
            true_idx = np.array([idx[t] for t in y_true])
            p_true = np.clip(probs[np.arange(len(true_idx)), true_idx], 1e-12, 1.0)
            out["nll"] = float(-np.log(p_true).mean())
            out["ece"] = float(expected_calibration_error(probs, true_idx))
            top = np.argsort(-probs, axis=1)[:, :3]
            out["top3_accuracy"] = float((top == true_idx[:, None]).any(axis=1).mean())
    return out


def per_class_report(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 average=None, zero_division=0)
    n_pred = pd.Series(np.asarray(y_pred, dtype=object)).value_counts()
    df = pd.DataFrame({"class": labels, "support": s.astype(int),
                       "n_predicted": [int(n_pred.get(c, 0)) for c in labels],
                       "precision": p, "recall": r, "f1": f})
    df["flag"] = np.where(df["support"] == 0, "no_support",
                          np.where(df["n_predicted"] == 0, "never_predicted", ""))
    return df


def confusion(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=pd.Index(labels, name="true"),
                        columns=pd.Index(labels, name="predicted"))


def top_confusions(cm: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    rows = []
    for t in cm.index:
        support = cm.loc[t].sum()
        for p_ in cm.columns:
            if t != p_ and cm.loc[t, p_] > 0:
                rows.append({"true": t, "predicted": p_, "count": int(cm.loc[t, p_]),
                             "share_of_true_class": cm.loc[t, p_] / support})
    df = pd.DataFrame(rows, columns=["true", "predicted", "count", "share_of_true_class"])
    return df.sort_values("count", ascending=False).head(k).reset_index(drop=True)


def expected_calibration_error(probs: np.ndarray, true_idx: np.ndarray, n_bins: int = 15) -> float:
    """ECE = sum_b (|B_b|/N) * |acc(B_b) - conf(B_b)| over equal-width confidence bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == true_idx
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return ece


# --------------------------------------------------------------------------
# Uncertainty and significance
# --------------------------------------------------------------------------
def bootstrap_ci(y_true, y_pred, labels: list[str], metric: str = "macro_f1",
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
                 groups: np.ndarray | None = None) -> tuple[float, float]:
    """Percentile bootstrap CI over images (or over groups, e.g. plant/leaf id)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    if groups is None:
        groups = np.arange(len(y_true))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        vals.append(_metric(y_true[idx], y_pred[idx], labels, metric))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _metric(y_true, y_pred, labels, metric):
    if metric == "accuracy":
        return float((y_true == y_pred).mean())
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 average=None, zero_division=0)
    m = s > 0
    return float({"macro_f1": f, "macro_recall": r, "macro_precision": p}[metric][m].mean())


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test for two models evaluated on the SAME images.

    b = images A got right and B got wrong, c = the reverse.
    Under H0 (equal error rate) b ~ Binomial(b + c, 0.5); two-sided exact p-value.
    """
    y_true = np.asarray(y_true, dtype=object)
    a_ok = np.asarray(pred_a, dtype=object) == y_true
    b_ok = np.asarray(pred_b, dtype=object) == y_true
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": p}


def paired_bootstrap_delta(y_true, pred_a, pred_b, labels, metric="macro_f1",
                           n_boot=1000, seed=0, groups=None) -> dict:
    """CI of metric(B) - metric(A) resampling the same images for both models."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=object)
    pa = np.asarray(pred_a, dtype=object)
    pb = np.asarray(pred_b, dtype=object)
    if groups is None:
        groups = np.arange(len(y_true))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    deltas = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        deltas.append(_metric(y_true[idx], pb[idx], labels, metric)
                      - _metric(y_true[idx], pa[idx], labels, metric))
    deltas = np.asarray(deltas)
    point = _metric(y_true, pb, labels, metric) - _metric(y_true, pa, labels, metric)
    lo, hi = np.nanpercentile(deltas, [2.5, 97.5])
    return {"delta": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "p_b_not_better": float((deltas <= 0).mean())}
