
import csv
import io
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "plant_doctor" / "Dataset"
OUTPUT = ROOT / "runs" / "abcl" / "preview"
SIZE = 256
SEED = 42


def extract_mask(image):
    h, w = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    border = np.concatenate([
        lab[:5].reshape(-1, 3),
        lab[-5:].reshape(-1, 3),
        lab[:, :5].reshape(-1, 3),
        lab[:, -5:].reshape(-1, 3),
    ])

    bg_color = np.median(border, axis=0)

    distance = np.linalg.norm(lab - bg_color, axis=2)
    border_distance = np.linalg.norm(border - bg_color, axis=1)
    threshold = max(12.0, np.percentile(border_distance, 90) + 6)

    candidate = (distance > threshold).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)

    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    mask[candidate == 1] = cv2.GC_PR_FGD

    seeds = cv2.erode(candidate, kernel)
    mask[seeds == 1] = cv2.GC_FGD

    if not seeds.any():
        return None

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            image, mask, None,
            bg_model, fg_model,
            5, cv2.GC_INIT_WITH_MASK
        )
    except cv2.error:
        return None

    binary = np.isin(
        mask, [cv2.GC_FGD, cv2.GC_PR_FGD]
    ).astype(np.uint8)

    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    final_mask = np.zeros((h, w), dtype=np.uint8)

    cv2.drawContours(
        final_mask, [largest], -1, 255, cv2.FILLED
    )

    ratio = np.mean(final_mask > 0)

    if not 0.08 <= ratio <= 0.95:
        return None

    return final_mask


def replace_background(image, mask):
    rng = np.random.default_rng(SEED)

    background = np.full_like(
        image, (65, 105, 145)
    ).astype(np.float32)

    noise = rng.normal(0, 12, image.shape[:2])
    background += noise[:, :, None]

    background = np.clip(
        background, 0, 255
    ).astype(np.uint8)

    return np.where(
        mask[:, :, None] > 0,
        image,
        background
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    manifest = subprocess.check_output(
        [
            "git", "show",
            "origin/feature/dataset:"
            "experiments/dataset/manifests/train.csv"
        ],
        cwd=ROOT
    ).decode("utf-8-sig")

    classes = defaultdict(list)

    for row in csv.DictReader(io.StringIO(manifest)):
        if row["is_augmented"] == "0":
            classes[row["class"]].append(row)

    rng = random.Random(SEED)
    passed = 0
    failed = 0

    for class_name, rows in sorted(classes.items()):
        rows.sort(key=lambda row: row["path"])
        selected = rng.sample(rows, min(2, len(rows)))

        for index, row in enumerate(selected):
            path = DATASET / row["path"]

            if not path.is_file():
                print("MISSING:", path)
                failed += 1
                continue

            image = cv2.imdecode(
                np.fromfile(path, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if image is None:
                print("UNREADABLE:", path)
                failed += 1
                continue

            image = cv2.resize(image, (SIZE, SIZE))
            mask = extract_mask(image)

            if mask is None:
                print("NEEDS REVIEW:", class_name)
                failed += 1
                continue

            replaced = replace_background(image, mask)
            visual_mask = cv2.cvtColor(
                mask, cv2.COLOR_GRAY2BGR
            )

            preview = np.hstack([
                image,
                visual_mask,
                replaced
            ])

            filename = (
                f"{class_name}_{index}.jpg"
            )

            cv2.imencode(".jpg", preview)[1].tofile(
                OUTPUT / filename
            )

            passed += 1
            print("GENERATED:", class_name)

    print("\nGenerated previews:", passed)
    print("Failed / needs review:", failed)
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
