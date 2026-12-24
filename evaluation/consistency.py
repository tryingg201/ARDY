"""Prediction consistency under controlled background replacement.

Given predictions on original images x_i and on the same leaves pasted on new
backgrounds x_i' (one or more variants per original), measure how much the
model changes its mind. These are the direct test of the ABCL hypothesis:
ABCL should lower them, especially for the classes with high sensitivity,
without lowering clean accuracy.

Per pair (p = softmax on x, q = softmax on x'):
    flip        = [argmax p != argmax q]
    JS(p, q)    = 0.5 * KL(p || m) + 0.5 * KL(q || m),  m = (p + q) / 2   (natural log, max ln 2)
    dp_true     = p[y] - q[y]           (drop in confidence for the true class)

Per class c (over the n_c pairs whose true label is c):
    flip_rate_c, mean_JS_c, mean_dp_true_c
    BSS_c (background sensitivity score) = mean_JS_c / ln 2   -> in [0, 1]

BSS_c here is an EVALUATION quantity measured on held-out pairs. The training
weights of ABCL must be estimated on training-only calibration images
(see research/experimental_protocol.md); never reuse test pairs for weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import Predictions

EPS = 1e-12


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0); q = np.clip(q, EPS, 1.0)
    m = 0.5 * (p + q)
    return 0.5 * (p * np.log(p / m)).sum(1) + 0.5 * (q * np.log(q / m)).sum(1)


def pair_predictions(original: Predictions, variant: Predictions,
                     key: str = "image_id") -> tuple[np.ndarray, np.ndarray]:
    """Return index arrays (i_orig, i_var) pairing each variant with its original.

    Pairing uses column ``key`` (e.g. image_id or source_filepath) when both files
    have it; for the variant file a ``source_filepath`` column matched against the
    original ``filepath`` also works. Otherwise rows are paired by position.
    """
    if original.class_names != variant.class_names:
        raise ValueError("Both predictions files must come from the same model class order")
    oe, ve = original.extra, variant.extra
    if oe is not None and ve is not None and key in oe.columns and key in ve.columns:
        o_keys, v_keys = oe[key].astype(str).to_numpy(), ve[key].astype(str).to_numpy()
    elif ve is not None and "source_filepath" in ve.columns:
        o_keys = np.asarray(original.filepaths, dtype=str)
        v_keys = ve["source_filepath"].astype(str).to_numpy()
    else:
        if len(original.filepaths) != len(variant.filepaths):
            raise ValueError("No pairing column found and lengths differ")
        n = len(original.filepaths)
        return np.arange(n), np.arange(n)
    pos = {k: i for i, k in enumerate(o_keys)}
    i_var = np.array([j for j, k in enumerate(v_keys) if k in pos], dtype=int)
    i_orig = np.array([pos[v_keys[j]] for j in i_var], dtype=int)
    if len(i_var) == 0:
        raise ValueError(f"No variant rows could be paired using '{key}'")
    return i_orig, i_var


def background_consistency(original: Predictions, variant: Predictions,
                           key: str = "image_id") -> tuple[dict, pd.DataFrame]:
    io_, iv = pair_predictions(original, variant, key)
    names = original.class_names
    idx = {c: i for i, c in enumerate(names)}
    y = original.y_true[io_]
    p, q = original.probs[io_], variant.probs[iv]
    flip = p.argmax(1) != q.argmax(1)
    js = js_divergence(p, q)
    has_true = np.array([t in idx for t in y])
    ti = np.array([idx.get(t, 0) for t in y])
    dp = np.where(has_true, p[np.arange(len(y)), ti] - q[np.arange(len(y)), ti], np.nan)
    correct_o = (p.argmax(1) == ti) & has_true
    correct_v = (q.argmax(1) == ti) & has_true

    summary = {
        "n_pairs": int(len(y)),
        "flip_rate": float(flip.mean()),
        "mean_js": float(js.mean()),
        "mean_bss": float(js.mean() / np.log(2)),
        "mean_true_prob_drop": float(np.nanmean(dp)),
        "accuracy_original": float(correct_o.mean()),
        "accuracy_background": float(correct_v.mean()),
        "accuracy_drop": float(correct_o.mean() - correct_v.mean()),
        # correct on original but wrong after background change
        "broken_by_background": float((correct_o & ~correct_v).mean()),
    }
    df = pd.DataFrame({"class": y, "flip": flip, "js": js, "dp_true": dp,
                       "correct_o": correct_o, "correct_v": correct_v})
    per_class = df.groupby("class").agg(
        n_pairs=("flip", "size"), flip_rate=("flip", "mean"), mean_js=("js", "mean"),
        mean_true_prob_drop=("dp_true", "mean"), acc_original=("correct_o", "mean"),
        acc_background=("correct_v", "mean")).reset_index()
    per_class["bss"] = per_class["mean_js"] / np.log(2)
    per_class["acc_drop"] = per_class["acc_original"] - per_class["acc_background"]
    per_class = per_class.sort_values("bss", ascending=False).reset_index(drop=True)
    summary["worst_class_flip_rate"] = float(per_class["flip_rate"].max())
    summary["worst_class_bss"] = float(per_class["bss"].max())
    return summary, per_class
