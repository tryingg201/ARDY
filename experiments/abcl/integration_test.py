
import csv
import random
import hashlib
from collections import Counter

import cv2
import numpy as np
import torch

from PIL import Image
from scipy import ndimage as ndi
from torchvision import models, transforms

from losses import ABCLLoss

from preview_backgrounds_v2 import (
    ROOT,
    DATASET,
    color_segmentation,
    grabcut_mask,
    load_training_manifest
)


SEED = 2026
SIZE = 256

OUTPUT = ROOT / "runs" / "abcl" / "integration"


# ======================================
# Quality Gate
# ======================================

def create_pair(image, seed):

    color = color_segmentation(image)
    grab = grabcut_mask(image)

    if color is None or grab is None:

        return image.copy(), False, "missing_mask", 0.0

    grab = grab > 0

    intersection = (color & grab).sum()
    union = (color | grab).sum()

    agreement = intersection / max(union, 1)

    if agreement < 0.55:

        return image.copy(), False, "low_agreement", agreement

    foreground = ndi.binary_fill_holes(
        color | grab
    )

    # Protect uncertain boundary pixels.

    foreground = ndi.binary_dilation(
        foreground,
        iterations=3
    )

    background = ~foreground

    # Only change background regions
    # connected to the image boundary.

    labels, _ = ndi.label(background)

    edge_labels = np.unique(
        np.concatenate([
            labels[0],
            labels[-1],
            labels[:, 0],
            labels[:, -1]
        ])
    )

    edge_labels = edge_labels[edge_labels != 0]

    background = np.isin(
        labels,
        edge_labels
    )

    changed_ratio = background.mean()

    if not 0.10 <= changed_ratio <= 0.85:

        return image.copy(), False, "invalid_area", agreement

    # Generate deterministic synthetic background.

    rng = np.random.default_rng(seed)

    color_value = rng.integers(
        45,
        215,
        size=3
    )

    texture = rng.normal(
        0,
        10,
        image.shape[:2]
    )

    new_background = np.broadcast_to(
        color_value,
        image.shape
    ).astype(np.float32).copy()

    new_background += texture[:, :, None]

    new_background = np.clip(
        new_background,
        0,
        255
    ).astype(np.uint8)

    modified = np.where(
        background[:, :, None],
        new_background,
        image
    )

    return modified, True, "accepted", agreement


# ======================================
# Image Transformation
# ======================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def to_tensor(image):

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return transform(
        Image.fromarray(rgb)
    )


# ======================================
# Real Training Images
# ======================================

def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    classes = load_training_manifest()

    rng = random.Random(SEED)

    records = []
    accepted = []
    rejected = []

    print("Device:", device)
    print("Generating training pairs...")

    for class_name, rows in sorted(classes.items()):

        # Select distinct original-image groups.

        groups = {}

        for row in sorted(
            rows,
            key=lambda x: x["path"]
        ):

            groups.setdefault(
                row["group_id"],
                row
            )

        candidates = list(groups.values())

        selected = rng.sample(
            candidates,
            min(6, len(candidates))
        )

        for index, row in enumerate(selected):

            path = DATASET / row["path"]

            if not path.is_file():

                print("MISSING:", path)
                continue

            image = cv2.imdecode(
                np.fromfile(
                    path,
                    dtype=np.uint8
                ),
                cv2.IMREAD_COLOR
            )

            if image is None:
                continue

            image = cv2.resize(
                image,
                (SIZE, SIZE)
            )

            image_seed = int.from_bytes(
                hashlib.sha256(
                    row["path"].encode("utf-8")
                ).digest()[:8],
                "big"
            )

            modified, valid, reason, agreement = create_pair(
                image,
                image_seed
            )

            label = int(row["class_idx"])

            record = {
                "class": class_name,
                "path": row["path"],
                "valid": valid,
                "reason": reason,
                "agreement": round(agreement, 4)
            }

            records.append(record)

            pair = (
                image,
                modified,
                label,
                valid
            )

            if valid:
                accepted.append(pair)
            else:
                rejected.append(pair)

            preview = np.hstack([
                image,
                modified
            ])

            filename = (
                f"{class_name}_{index}_{reason}.jpg"
            )

            cv2.imencode(
                ".jpg",
                preview
            )[1].tofile(OUTPUT / filename)

        print("Processed:", class_name)

    # ======================================
    # Save Quality Report
    # ======================================

    with open(
        OUTPUT / "quality_report.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class",
                "path",
                "valid",
                "reason",
                "agreement"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nQuality Gate Results")

    print("Accepted:", len(accepted))
    print("Rejected:", len(rejected))
    print("Reasons:", dict(
        Counter(r["reason"] for r in records)
    ))

    # ======================================
    # Real Model Smoke Test
    # ======================================

    batch = accepted[:3] + rejected[:1]

    if len(batch) < 2 or not accepted:

        raise RuntimeError(
            "Insufficient pairs for integration test"
        )

    print("\nStarting MobileNetV2 smoke test")

    # Random initialization.
    # No pretrained model download.

    model = models.mobilenet_v2(
        weights=None,
        num_classes=23
    ).to(device)

    model.train()

    original_batch = torch.stack([
        to_tensor(item[0])
        for item in batch
    ]).to(device)

    modified_batch = torch.stack([
        to_tensor(item[1])
        for item in batch
    ]).to(device)

    targets = torch.tensor([
        item[2] for item in batch
    ], device=device)

    valid_mask = torch.tensor([
        item[3] for item in batch
    ], dtype=torch.bool, device=device)

    criterion = ABCLLoss(
        num_classes=23,
        mode="fixed"
    ).to(device)

    original_logits = model(original_batch)
    modified_logits = model(modified_batch)

    result = criterion(
        original_logits,
        targets,
        modified_logits,
        valid_mask
    )

    assert torch.isfinite(result["loss"])

    result["loss"].backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert gradients

    assert all(
        torch.isfinite(grad).all().item()
        for grad in gradients
    )

    print("Batch size:", len(batch))
    print("Valid pairs:", result["valid_pairs"])
    print("Classification:", result["classification"].item())
    print("Consistency:", result["consistency"].item())
    print("Total loss:", result["loss"].item())

    print("\nPASS: Real image integration")
    print("PASS: MobileNetV2 forward/backward")
    print("PASS: Finite gradients")

    print("\nINTEGRATION TEST PASSED")


if __name__ == "__main__":
    main()
