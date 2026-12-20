
import csv
import json
import random
import hashlib
import subprocess
from collections import defaultdict

import cv2
import numpy as np

from integration_test import (
    create_pair,
    ROOT,
    DATASET,
    SIZE
)

SEED = 42
SAMPLES_PER_CLASS = 100

OUTPUT = ROOT / "runs" / "abcl" / "pair_cache"


def main():

    OUTPUT.mkdir(parents=True, exist_ok=True)

    image_dir = OUTPUT / "images"
    image_dir.mkdir(exist_ok=True)

    commit = subprocess.check_output(
        [
            "git",
            "rev-parse",
            "origin/feature/dataset"
        ],
        cwd=ROOT,
        text=True
    ).strip()

    manifest_bytes = subprocess.check_output(
        [
            "git",
            "show",
            f"{commit}:experiments/dataset/manifests/train.csv"
        ],
        cwd=ROOT
    )

    manifest_hash = hashlib.sha256(
        manifest_bytes
    ).hexdigest()

    rows = list(csv.DictReader(
        manifest_bytes.decode("utf-8-sig").splitlines()
    ))

    classes = defaultdict(dict)

    for row in rows:

        if row["is_augmented"] != "0":
            continue

        classes[row["class"]].setdefault(
            row["group_id"],
            row
        )

    rng = random.Random(SEED)

    results = []

    for class_name, groups in sorted(
        classes.items()
    ):

        candidates = sorted(
            groups.values(),
            key=lambda row: row["path"]
        )

        selected = rng.sample(
            candidates,
            min(SAMPLES_PER_CLASS, len(candidates))
        )

        accepted = 0
        rejected = 0

        for row in selected:

            path = DATASET / row["path"]

            if not path.is_file():
                raise FileNotFoundError(path)

            image = cv2.imdecode(
                np.fromfile(path, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if image is None:
                raise ValueError(
                    f"Unreadable image: {path}"
                )

            image = cv2.resize(
                image,
                (SIZE, SIZE)
            )

            key = hashlib.sha256(
                row["path"].encode("utf-8")
            ).hexdigest()

            image_seed = int(key[:16], 16)

            modified, valid, reason, agreement = create_pair(
                image,
                image_seed
            )

            modified_path = ""

            if valid:

                filename = f"{key}.png"

                success, encoded = cv2.imencode(
                    ".png", modified
                )

                if not success:
                    raise RuntimeError(
                        "PNG encoding failed"
                    )

                encoded.tofile(image_dir / filename)

                modified_path = f"images/{filename}"

                accepted += 1

            else:
                rejected += 1

            results.append({
                "path": row["path"],
                "class": class_name,
                "class_idx": row["class_idx"],
                "group_id": row["group_id"],
                "valid": valid,
                "modified_path": modified_path,
                "reason": reason,
                "agreement": round(agreement, 4)
            })

        print(
            f"{class_name}: "
            f"accepted={accepted}, "
            f"rejected={rejected}",
            flush=True
        )

    with open(
        OUTPUT / "pair_manifest.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "path",
                "class",
                "class_idx",
                "group_id",
                "valid",
                "modified_path",
                "reason",
                "agreement"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    accepted = sum(
        row["valid"] for row in results
    )

    metadata = {
        "dataset_commit": commit,
        "manifest_sha256": manifest_hash,
        "seed": SEED,
        "samples_per_class": SAMPLES_PER_CLASS,
        "image_size": SIZE,
        "quality_gate_threshold": 0.55,
        "total": len(results),
        "accepted": accepted,
        "rejected": len(results) - accepted
    }

    with open(
        OUTPUT / "metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2
        )

    print("\nCACHE GENERATION COMPLETE")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
