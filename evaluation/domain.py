"""Controlled (PlantVillage) vs real-world (PlantDoc) evaluation on shared classes.

Both domains are scored on exactly the same set of shared classes S, so the gap
is not inflated by classes that exist in only one dataset.

Two protocols are always reported:

* ``full``       argmax over ALL model outputs. Predicting a class outside S
                 (e.g. Tomato__Target_Spot for a PlantDoc image) counts as wrong.
                 This is what a deployed app would do.
* ``restricted`` probabilities renormalised over S, argmax inside S.
                 Isolates confusion among the shared diseases.

Domain gap for a metric M (computed per protocol):
    gap_abs = M(PlantVillage test | S) - M(PlantDoc | S)
    gap_rel = gap_abs / M(PlantVillage test | S)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io import Predictions
from .metrics import per_class_report, summary_metrics


def load_mapping(path: str | Path, include_assumed_healthy: bool = True,
                 include_low_support: bool = True) -> dict[str, str]:
    """Return {internal_class: plantdoc_class} for the shared classes.

    Defaults give all 19 shared classes of the frozen PlantDoc manifest.
    """
    cfg = json.loads(Path(path).read_text())
    out = {}
    for internal, spec in cfg["shared_classes"].items():
        if spec.get("type") == "assumed_healthy" and not include_assumed_healthy:
            continue
        if spec.get("type") == "low_support" and not include_low_support:
            continue
        out[internal] = spec["plantdoc"]
    return out


# Reported variants of the shared-class set: name -> (include_assumed_healthy, include_low_support)
GAP_VARIANTS = {
    "shared_19": (True, True),        # primary: the frozen external manifest
    "shared_18": (True, False),       # without spider mites (2 PlantDoc images)
    "disease_only_15": (False, False),
}


def to_internal_labels(pred: Predictions, mapping: dict[str, str]) -> Predictions:
    """Translate true labels of an external set (PlantDoc names) to internal names.

    Images whose label is not in the mapping are dropped (and counted in meta).
    Labels already in internal names are kept, so this is safe to call on
    PlantVillage predictions too.
    """
    reverse = {v: k for k, v in mapping.items()}
    internal = set(mapping)
    keep, labels = [], []
    for i, t in enumerate(pred.y_true):
        if t in internal:
            keep.append(i); labels.append(t)
        elif t in reverse:
            keep.append(i); labels.append(reverse[t])
    keep = np.asarray(keep, dtype=int)
    meta = dict(pred.meta, dropped_unshared=int(len(pred.y_true) - len(keep)))
    return Predictions(filepaths=[pred.filepaths[i] for i in keep],
                       y_true=np.asarray(labels, dtype=object),
                       probs=pred.probs[keep], class_names=pred.class_names, meta=meta,
                       extra=None if pred.extra is None else pred.extra.iloc[keep].reset_index(drop=True))


def shared_predictions(pred: Predictions, shared: list[str], protocol: str) -> np.ndarray:
    names = np.asarray(pred.class_names, dtype=object)
    if protocol == "full":
        return names[pred.probs.argmax(axis=1)]
    if protocol == "restricted":
        cols = [pred.class_names.index(c) for c in shared]
        sub = pred.probs[:, cols]
        return np.asarray(shared, dtype=object)[sub.argmax(axis=1)]
    raise ValueError("protocol must be 'full' or 'restricted'")


def domain_gap(internal_pred: Predictions, external_pred: Predictions,
               mapping: dict[str, str]) -> dict:
    """Compute shared-class metrics in both domains and the gap, for both protocols."""
    missing = [c for c in mapping if c not in internal_pred.class_names]
    if missing:
        raise ValueError(f"Mapped classes not in model outputs: {missing}")
    shared = [c for c in internal_pred.class_names if c in mapping]  # model order
    pv = to_internal_labels(internal_pred, {c: c for c in shared})
    pd_ = to_internal_labels(external_pred, {c: mapping[c] for c in shared})

    result = {"shared_classes": shared, "n_internal": len(pv.y_true),
              "n_external": len(pd_.y_true),
              "external_dropped_unshared": pd_.meta.get("dropped_unshared", 0),
              "protocols": {}}
    for protocol in ("full", "restricted"):
        yp_pv = shared_predictions(pv, shared, protocol)
        yp_pd = shared_predictions(pd_, shared, protocol)
        m_pv = summary_metrics(pv.y_true, yp_pv, shared)
        m_pd = summary_metrics(pd_.y_true, yp_pd, shared)
        gap = {}
        for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy"):
            a, b = m_pv[k], m_pd[k]
            gap[k] = {"internal": a, "external": b, "gap_abs": a - b,
                      "gap_rel": (a - b) / a if a else float("nan")}
        pc_pv = per_class_report(pv.y_true, yp_pv, shared).set_index("class")
        pc_pd = per_class_report(pd_.y_true, yp_pd, shared).set_index("class")
        per_class = pd.DataFrame({
            "support_internal": pc_pv["support"], "support_external": pc_pd["support"],
            "recall_internal": pc_pv["recall"], "recall_external": pc_pd["recall"],
            "f1_internal": pc_pv["f1"], "f1_external": pc_pd["f1"],
        })
        per_class["f1_gap"] = per_class["f1_internal"] - per_class["f1_external"]
        if protocol == "full":
            outside = ~np.isin(yp_pd, shared)
            result["external_predicted_outside_shared"] = float(outside.mean()) if len(outside) else 0.0
        result["protocols"][protocol] = {"internal": m_pv, "external": m_pd, "gap": gap,
                                         "per_class": per_class.reset_index().to_dict(orient="records"),
                                         "_y": (pv.y_true, yp_pv, pd_.y_true, yp_pd)}
    return result
