"""Run a checkpoint over a manifest and save a predictions file.

Two back ends:
* PyTorch / torchvision (``--framework torch --arch efficientnet_b0|mobilenet_v2``),
  the format of experiments/baselines and experiments/abcl checkpoints. The
  preprocessing is fixed by the architecture and matches the training code.
* Keras (``--framework keras``, default for .h5/.keras files), e.g. the legacy
  plant_doctor/crop_model.h5. Keras modes are listed below.

Preprocessing MUST match how each model was trained, otherwise the metrics
measure the preprocessing bug, not the model:

    legacy_rescale   x / 255                      (legacy crop_model.h5, api.py)
    mobilenet_v2     x / 127.5 - 1  -> [-1, 1]    (keras.applications.mobilenet_v2.preprocess_input)
    efficientnet     raw 0..255                   (Keras EfficientNetB0 rescales inside the model)
    none             raw 0..255, float32

Each checkpoint's mode must be recorded in its run config. The mode is saved in the predictions sidecar.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .io import Predictions

PREPROCESSING = {
    "legacy_rescale": lambda x: x / 255.0,
    "mobilenet_v2": lambda x: x / 127.5 - 1.0,
    "efficientnet": lambda x: x,
    "none": lambda x: x,
}

INTERPOLATION = {
    "nearest": Image.NEAREST,     # Keras ImageDataGenerator.flow_from_directory default (legacy training)
    "bilinear": Image.BILINEAR,   # tf.keras.utils.image_dataset_from_directory default
    "bicubic": Image.BICUBIC,     # PIL Image.resize default (used by legacy api.py)
}


def sha256_of(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def load_image(path: str, size: tuple[int, int], interpolation: str) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize(size, INTERPOLATION[interpolation])
        return np.asarray(im, dtype=np.float32)


def _softmax_if_needed(out: np.ndarray) -> np.ndarray:
    """Return probabilities. Applies softmax if the model outputs logits."""
    sums = out.sum(axis=1)
    if np.all(out >= 0) and np.allclose(sums, 1.0, atol=1e-3):
        return out
    z = out - out.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_class_names(path: str | os.PathLike) -> list[str]:
    """Class order from a JSON list, a JSON object with 'class_names', or a .txt (one per line)."""
    path = Path(path)
    if path.suffix == ".txt":
        return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data["class_names"] if "class_names" in data else data["classes"]
    return list(data)


def predict_manifest(model_path: str, manifest, class_names: list[str], preprocessing: str,
                     img_size: int = 224, interpolation: str = "bilinear",
                     batch_size: int = 32, run_name: str | None = None,
                     tta_flip: bool = False) -> Predictions:
    """Predict every image of ``manifest`` (DataFrame with filepath, label)."""
    import tensorflow as tf  # imported lazily so metric commands do not need TensorFlow

    if preprocessing not in PREPROCESSING:
        raise ValueError(f"preprocessing must be one of {sorted(PREPROCESSING)}")
    model = tf.keras.models.load_model(model_path, compile=False)
    n_out = int(model.output_shape[-1])
    if n_out != len(class_names):
        raise ValueError(f"Model has {n_out} outputs but {len(class_names)} class names were given")

    prep = PREPROCESSING[preprocessing]
    size = (img_size, img_size)
    paths = manifest["filepath"].tolist()
    probs = np.zeros((len(paths), n_out), dtype=np.float64)
    t0 = time.time()
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        x = np.stack([load_image(p, size, interpolation) for p in batch_paths])
        x = prep(x).astype(np.float32)
        out = np.asarray(model(x, training=False))
        if tta_flip:
            out = (out + np.asarray(model(x[:, :, ::-1, :], training=False))) / 2.0
        probs[start:start + len(batch_paths)] = _softmax_if_needed(out)
    elapsed = time.time() - t0

    extra_cols = [c for c in manifest.columns if c not in ("filepath", "label")]
    meta = {
        "run_name": run_name or Path(model_path).stem,
        "model_path": str(model_path),
        "model_sha256": sha256_of(model_path),
        "preprocessing": preprocessing,
        "img_size": img_size,
        "interpolation": interpolation,
        "tta_flip": tta_flip,
        "git_commit": git_commit(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(elapsed, 2),
        "ms_per_image": round(1000 * elapsed / max(len(paths), 1), 2),
        "tensorflow": tf.__version__,
    }
    return Predictions(filepaths=paths,
                       y_true=manifest["label"].astype(str).to_numpy(dtype=object),
                       probs=probs, class_names=list(class_names), meta=meta,
                       extra=manifest[extra_cols] if extra_cols else None)


# --------------------------------------------------------------------------
# PyTorch / torchvision checkpoints (experiments/baselines, experiments/abcl)
# --------------------------------------------------------------------------
TORCH_ARCHS = ("efficientnet_b0", "mobilenet_v2")


def torch_transform(arch: str, img_size: int = 224):
    """Exactly the preprocessing of experiments/baselines/data/dataset.py and
    experiments/abcl/paired_dataset.py.read_image (evaluation, no augmentation):
    bilinear resize to 224x224 -> ToTensor -> ImageNet mean/std (EfficientNetB0)
    or x * 2 - 1 (MobileNetV2)."""
    from torchvision import transforms
    if arch not in TORCH_ARCHS:
        raise ValueError(f"arch must be one of {TORCH_ARCHS}")
    base = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    def apply(img):
        x = base(img)
        return x * 2.0 - 1.0 if arch == "mobilenet_v2" else normalize(x)
    return apply


def load_torch_model(checkpoint: str, arch: str, num_classes: int):
    import torch
    from torchvision import models
    model = getattr(models, arch)(weights=None, num_classes=num_classes)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    info = {k: ckpt[k] for k in ("epoch", "best_val_f1") if isinstance(ckpt, dict) and k in ckpt}
    return model, info


def predict_manifest_torch(checkpoint: str, manifest, class_names: list[str], arch: str,
                           img_size: int = 224, batch_size: int = 32, run_name: str | None = None,
                           tta_flip: bool = False) -> Predictions:
    import torch
    model, info = load_torch_model(checkpoint, arch, len(class_names))
    transform = torch_transform(arch, img_size)
    paths = manifest["filepath"].tolist()
    probs = np.zeros((len(paths), len(class_names)), dtype=np.float64)
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start:start + batch_size]
            xs = []
            for p in batch_paths:
                with Image.open(p) as im:
                    xs.append(transform(im.convert("RGB")))
            x = torch.stack(xs)
            logits = model(x)
            if tta_flip:
                logits = (logits + model(torch.flip(x, dims=[3]))) / 2.0
            probs[start:start + len(batch_paths)] = torch.softmax(logits.double(), dim=1).numpy()
    elapsed = time.time() - t0
    extra_cols = [c for c in manifest.columns if c not in ("filepath", "label")]
    meta = {
        "run_name": run_name or Path(checkpoint).parent.name or Path(checkpoint).stem,
        "framework": "torch",
        "model_path": str(checkpoint),
        "model_sha256": sha256_of(checkpoint),
        "arch": arch,
        "preprocessing": "torch_imagenet" if arch == "efficientnet_b0" else "torch_mobilenet_pm1",
        "img_size": img_size,
        "interpolation": "bilinear",
        "tta_flip": tta_flip,
        "checkpoint_info": info,
        "git_commit": git_commit(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seconds": round(elapsed, 2),
        "ms_per_image": round(1000 * elapsed / max(len(paths), 1), 2),
        "torch": torch.__version__,
    }
    return Predictions(filepaths=paths,
                       y_true=manifest["label"].astype(str).to_numpy(dtype=object),
                       probs=probs, class_names=list(class_names), meta=meta,
                       extra=manifest[extra_cols] if extra_cols else None)
