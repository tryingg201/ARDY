import csv
import io
import json
import random
import hashlib
import subprocess
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import numpy as np
from scipy import ndimage as ndi

from preview_backgrounds_v2 import (
    ROOT,
    DATASET,
    color_segmentation,
    grabcut_mask
)

SEED = 20261224
SAMPLES_PER_CLASS = 10
SIZE = 256

COMMIT = "24f9065ba0e4323fd3611ae6bee306bdcfee536a"

OUTPUT = ROOT / "runs" / "background_robustness" / "campaign_v1"

BACKGROUNDS = {
    "soil": (65, 100, 145),
    "vegetation": (45, 125, 55),
    "neutral": (160, 160, 160)
}


def load_manifest(name):
    raw = subprocess.check_output([
        "git", "show",
        f"{COMMIT}:experiments/dataset/manifests/{name}"
    ], cwd=ROOT)

    rows = list(csv.DictReader(
        io.StringIO(raw.decode("utf-8-sig"))
    ))

    return rows, hashlib.sha256(raw).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def background_mask(image):
    color = color_segmentation(image)
    grab = grabcut_mask(image)

    if color is None or grab is None:
        return None, "missing_mask", 0.0

    grab = grab > 0

    agreement = float(
        (color & grab).sum() /
        max((color | grab).sum(), 1)
    )

    if agreement < 0.55:
        return None, "low_agreement", agreement

    foreground = ndi.binary_fill_holes(color | grab)

    foreground = ndi.binary_dilation(
        foreground, iterations=3
    )

    labels, _ = ndi.label(~foreground)

    edge_labels = np.unique(np.concatenate([
        labels[0], labels[-1],
        labels[:, 0], labels[:, -1]
    ]))

    edge_labels = edge_labels[edge_labels != 0]

    background = np.isin(labels, edge_labels)

    if not 0.10 <= background.mean() <= 0.85:
        return None, "invalid_area", agreement

    return background, "accepted", agreement


def replace_background(image, mask, kind, seed):
    rng = np.random.default_rng(seed)

    base = np.broadcast_to(
        BACKGROUNDS[kind],
        image.shape
    ).astype(np.float32).copy()

    fine = rng.normal(0, 8, image.shape[:2])

    coarse = rng.normal(0, 18, (16, 16))

    coarse = cv2.resize(
        coarse, (SIZE, SIZE),
        interpolation=cv2.INTER_CUBIC
    )

    texture = fine + coarse

    base += texture[:, :, None]

    base = np.clip(base, 0, 255).astype(np.uint8)

    modified = np.where(
        mask[:, :, None], base, image
    )

    assert np.array_equal(
        modified[~mask], image[~mask]
    )

    return modified


def save_png(path, image):
    success, encoded = cv2.imencode(".png", image)

    if not success:
        raise RuntimeError(f"Encoding failed: {path}")

    encoded.tofile(path)


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            "Campaign already exists. Do not overwrite evidence."
        )

    train, _ = load_manifest("train.csv")
    val, _ = load_manifest("val.csv")
    test, manifest_hash = load_manifest("test_original.csv")

    test_groups = {r["group_id"] for r in test}

    assert not test_groups.intersection(
        r["group_id"] for r in train
    )

    assert not test_groups.intersection(
        r["group_id"] for r in val
    )

    groups = defaultdict(dict)

    for row in sorted(test, key=lambda r: r["path"]):
        assert row["is_augmented"] == "0"
        assert row["split"] == "test"

        groups[row["class"]].setdefault(
            row["group_id"], row
        )

    assert len(groups) == 23

    rng = random.Random(SEED)

    selected = []

    for name, candidates in sorted(groups.items()):
        assert len(candidates) >= SAMPLES_PER_CLASS

        selected.extend(rng.sample(
            list(candidates.values()),
            SAMPLES_PER_CLASS
        ))

    assert len(selected) == 230
    assert len({r["group_id"] for r in selected}) == 230

    OUTPUT.mkdir(parents=True)
    (OUTPUT / "images").mkdir()
    (OUTPUT / "previews").mkdir()

    write_csv(OUTPUT / "selected_images.csv", selected)

    protocol = {
        "dataset_commit": COMMIT,
        "manifest_sha256": manifest_hash,
        "seed": SEED,
        "samples_per_class": SAMPLES_PER_CLASS,
        "selected_images": len(selected),
        "backgrounds_bgr": BACKGROUNDS,
        "agreement_threshold": 0.55,
        "background_area_range": [0.10, 0.85],
        "boundary_dilation": 3,
        "selection": "Random unique original test groups",
        "replacement": "Synthetic colored textured backgrounds",
        "rejected_policy": "No replacement or resampling"
    }

    (OUTPUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8"
    )

    quality = []
    pairs = []
    counts = Counter()

    for i, row in enumerate(selected, 1):

        path = DATASET / row["path"]

        assert path.is_file(), path

        raw = path.read_bytes()

        assert hashlib.md5(raw).hexdigest() == row["md5"], path

        image = cv2.imdecode(
            np.frombuffer(raw, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        assert image is not None, path
        assert image.shape[:2] == (SIZE, SIZE), path

        key = hashlib.sha256(
            row["path"].encode("utf-8")
        ).hexdigest()

        cv2.setRNGSeed(int(key[:8], 16) % (2**31 - 1))

        mask, reason, agreement = background_mask(image)

        valid = mask is not None

        quality.append({
            "image_id": key,
            "path": row["path"],
            "class": row["class"],
            "class_idx": row["class_idx"],
            "group_id": row["group_id"],
            "accepted": valid,
            "reason": reason,
            "agreement": agreement,
            "background_ratio": float(mask.mean()) if valid else 0
        })

        counts[reason] += 1

        if valid:
            variants = []

            for kind in BACKGROUNDS:
                seed = int.from_bytes(
                    hashlib.sha256(
                        f"{SEED}:{key}:{kind}".encode()
                    ).digest()[:8],
                    "big"
                )

                modified = replace_background(
                    image, mask, kind, seed
                )

                filename = f"{key}_{kind}.png"

                save_png(
                    OUTPUT / "images" / filename,
                    modified
                )

                variants.append(modified)

                pairs.append({
                    "image_id": key,
                    "original_path": row["path"],
                    "modified_path": f"images/{filename}",
                    "class": row["class"],
                    "class_idx": row["class_idx"],
                    "group_id": row["group_id"],
                    "background": kind,
                    "seed": seed
                })

            preview = np.hstack([
                image,
                cv2.cvtColor(
                    mask.astype(np.uint8) * 255,
                    cv2.COLOR_GRAY2BGR
                ),
                *variants
            ])

            save_png(
                OUTPUT / "previews" /
                f"{i:03d}_{row['class_idx']}_{key[:8]}.png",
                preview
            )

        if i % 10 == 0:
            print(
                f"Processed {i}/230 | "
                f"Accepted: {counts['accepted']}",
                flush=True
            )

    write_csv(OUTPUT / "quality_report.csv", quality)

    assert pairs, "No accepted pairs"

    write_csv(OUTPUT / "pair_manifest.csv", pairs)

    assert len(pairs) == counts["accepted"] * 3

    summary = {
        "selected": len(selected),
        "accepted": counts["accepted"],
        "rejected": len(selected) - counts["accepted"],
        "modified_images": len(pairs),
        "reasons": dict(counts),
        "accepted_per_class": dict(Counter(
            r["class"] for r in quality if r["accepted"]
        ))
    }

    (OUTPUT / "generation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print("PASS: Held-out background pairs generated")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
