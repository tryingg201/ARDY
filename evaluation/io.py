"""Manifests and predictions files.

Manifest (CSV) - the list of images to evaluate. Required columns:
    filepath   path to the image (absolute, or relative to --root)
    label      true class name
Optional columns kept as metadata: split, domain, group_id, image_id.
``group_id`` identifies the source leaf (see source_group_id); it is used for
group-aware bootstrap CIs and must be used by the split so copies never cross splits.

Predictions file (CSV) + sidecar ``<name>.meta.json``. Columns:
    filepath, true_label, pred_label, prob::<class_1>, ..., prob::<class_K>
The ``prob::`` columns are in the model's own class order, which is also
stored in the sidecar as ``class_names``.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PROB_PREFIX = "prob::"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# The Apple and Corn folders come from the Kaggle "augmented" PlantVillage copy:
# '<uuid>___FREC_Scab 3430_270deg.JPG' is a rotated copy of '<uuid>___FREC_Scab 3430.JPG'.
# All copies of one source leaf must share a group (same split, resampled together).
AUG_SUFFIX = re.compile(r"(_(new30degFlipLR|new30degFlipTB|newGRR|newPixel25|flipLR|flipTB|90deg|180deg|270deg))+$",
                        re.IGNORECASE)


def source_group_id(filepath: str, label: str) -> str:
    """Group id of the source leaf: class + file stem with augmentation suffixes removed."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    return f"{label}/{AUG_SUFFIX.sub('', stem)}"


# --------------------------------------------------------------------------
# Manifests
# --------------------------------------------------------------------------
def manifest_from_folder(root: str | os.PathLike, split: str | None = None,
                         domain: str | None = None,
                         skip_dirs: tuple[str, ...] = ()) -> pd.DataFrame:
    """Build a manifest from an ImageFolder layout: root/<class>/<image>.

    Only images directly inside each class folder are used (no recursion), so
    a stray nested copy such as ``Dataset/Dataset/`` is never read as a class.
    """
    root = Path(root)
    rows = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if class_dir.name in skip_dirs:
            continue
        images = [p for p in sorted(class_dir.iterdir())
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if not images:
            continue
        for img in images:
            rows.append({"filepath": str(img), "label": class_dir.name})
    df = pd.DataFrame(rows, columns=["filepath", "label"])
    df["group_id"] = [source_group_id(f, l) for f, l in zip(df["filepath"], df["label"])]
    if split is not None:
        df["split"] = split
    if domain is not None:
        df["domain"] = domain
    return df


def read_manifest(path: str | os.PathLike, root: str | os.PathLike | None = None,
                  split: str | None = None, check_files: bool = True) -> pd.DataFrame:
    """Read and validate a manifest CSV; optionally keep a single split."""
    df = pd.read_csv(path)
    # Accept the feature/dataset manifests as they are:
    #   PlantVillage: path, class, ...   PlantDoc: path, plantdoc_class, mapped_class, use_for_eval, ...
    if "filepath" not in df.columns and "path" in df.columns:
        df = df.rename(columns={"path": "filepath"})
    if "label" not in df.columns:
        for alias in ("mapped_class", "class"):
            if alias in df.columns:
                df = df.rename(columns={alias: "label"})
                break
    if "use_for_eval" in df.columns:
        df = df[df["use_for_eval"].astype(str).str.lower() == "true"].reset_index(drop=True)
    missing = {"filepath", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {path} is missing columns: {sorted(missing)}")
    if split is not None:
        if "split" not in df.columns:
            raise ValueError(f"--split {split!r} given but manifest has no 'split' column")
        df = df[df["split"] == split].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No rows with split == {split!r} in {path}")
    if root is not None:
        df["filepath"] = [p if os.path.isabs(p) else os.path.join(str(root), p)
                          for p in df["filepath"]]
    if df["filepath"].duplicated().any():
        dups = df.loc[df["filepath"].duplicated(), "filepath"].head(5).tolist()
        raise ValueError(f"Manifest has duplicated filepaths, e.g. {dups}")
    if check_files:
        absent = [p for p in df["filepath"] if not os.path.isfile(p)]
        if absent:
            raise FileNotFoundError(f"{len(absent)} manifest files not found, e.g. {absent[:3]}")
    return df


# --------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------
@dataclass
class Predictions:
    """Predictions of one model on one evaluation set."""
    filepaths: list[str]
    y_true: np.ndarray            # true labels (strings, in the set's own label space)
    probs: np.ndarray             # (N, K) probabilities in model class order
    class_names: list[str]        # model output classes, length K
    meta: dict = field(default_factory=dict)
    extra: pd.DataFrame | None = None  # optional manifest metadata (split, group_id...)

    @property
    def y_pred(self) -> np.ndarray:
        return np.asarray(self.class_names, dtype=object)[self.probs.argmax(axis=1)]

    @property
    def name(self) -> str:
        return self.meta.get("run_name") or self.meta.get("model_name") or "model"

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame({"filepath": self.filepaths,
                           "true_label": self.y_true,
                           "pred_label": self.y_pred})
        probs = pd.DataFrame(self.probs, columns=[PROB_PREFIX + c for c in self.class_names])
        parts = [df, probs]
        if self.extra is not None:
            parts.insert(1, self.extra.reset_index(drop=True))
        return pd.concat(parts, axis=1)

    def save(self, path: str | os.PathLike) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_csv(path, index=False)
        meta = dict(self.meta, class_names=list(self.class_names), n_images=len(self.filepaths))
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Predictions":
        path = Path(path)
        df = pd.read_csv(path)
        prob_cols = [c for c in df.columns if c.startswith(PROB_PREFIX)]
        if not prob_cols:
            raise ValueError(f"{path} has no '{PROB_PREFIX}<class>' columns")
        class_names = [c[len(PROB_PREFIX):] for c in prob_cols]
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if meta.get("class_names") and list(meta["class_names"]) != class_names:
            raise ValueError(f"{path}: probability columns disagree with class_names in sidecar")
        meta.setdefault("run_name", path.stem)
        known = {"filepath", "true_label", "pred_label", *prob_cols}
        extra_cols = [c for c in df.columns if c not in known]
        return cls(filepaths=df["filepath"].astype(str).tolist(),
                   y_true=df["true_label"].astype(str).to_numpy(dtype=object),
                   probs=df[prob_cols].to_numpy(dtype=np.float64),
                   class_names=class_names,
                   meta=meta,
                   extra=df[extra_cols] if extra_cols else None)
