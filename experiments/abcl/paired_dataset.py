
import csv
import json
import hashlib
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from losses import BackgroundSensitivity


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "plant_doctor" / "Dataset"
CACHE = ROOT / "runs" / "abcl" / "pair_cache"

NUM_CLASSES = 23
MIN_PAIRS = 10


# ======================================
# Image Preprocessing
# ======================================

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def read_image(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    image = cv2.imdecode(
        np.fromfile(path, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise ValueError(
            f"Cannot read image: {path}"
        )

    image = cv2.resize(
        image,
        (256, 256)
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return preprocess(
        Image.fromarray(image)
    )


# ======================================
# Paired Training Dataset
# ======================================

class PairedDataset(Dataset):

    def __init__(self):

        with open(
            CACHE / "metadata.json",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        with open(
            CACHE / "pair_manifest.csv",
            encoding="utf-8"
        ) as file:

            self.rows = list(
                csv.DictReader(file)
            )

        self.verify_manifest()

    def verify_manifest(self):

        commit = self.metadata["dataset_commit"]

        manifest_bytes = subprocess.check_output(
            [
                "git",
                "show",
                f"{commit}:"
                "experiments/dataset/manifests/train.csv"
            ],
            cwd=ROOT
        )

        actual_hash = hashlib.sha256(
            manifest_bytes
        ).hexdigest()

        assert (
            actual_hash
            == self.metadata["manifest_sha256"]
        ), "Dataset manifest has changed"

        training_rows = list(csv.DictReader(
            manifest_bytes.decode(
                "utf-8-sig"
            ).splitlines()
        ))

        training_paths = {
            row["path"]: row
            for row in training_rows
        }

        seen_paths = set()
        seen_groups = set()

        for row in self.rows:

            assert row["path"] in training_paths

            source = training_paths[row["path"]]

            assert source["class_idx"] == row["class_idx"]
            assert source["group_id"] == row["group_id"]
            assert source["is_augmented"] == "0"

            assert row["path"] not in seen_paths

            seen_paths.add(row["path"])

            group = (
                row["class_idx"],
                row["group_id"]
            )

            assert group not in seen_groups
            seen_groups.add(group)

            if row["valid"] == "True":

                assert (
                    CACHE / row["modified_path"]
                ).is_file()

        assert len(self.rows) == self.metadata["total"]

        print("PASS: Cache matches training manifest")
        print("PASS: No duplicate selected groups")
        print("PASS: Cached pairs exist")

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        original = read_image(
            DATASET / row["path"]
        )

        valid = row["valid"] == "True"

        if valid:

            modified = read_image(
                CACHE / row["modified_path"]
            )

        else:

            modified = original.clone()

        return {
            "original": original,
            "modified": modified,
            "label": int(row["class_idx"]),
            "valid": valid
        }


# ======================================
# Estimate Sensitivity from Fixed Baseline
# ======================================

@torch.no_grad()
def estimate_sensitivity(
    model,
    loader,
    device,
    min_pairs=MIN_PAIRS
):

    model.eval()

    estimator = BackgroundSensitivity(
        NUM_CLASSES
    )

    for batch in loader:

        valid = batch["valid"]

        if not valid.any():
            continue

        original = batch["original"][valid].to(device)
        modified = batch["modified"][valid].to(device)
        labels = batch["label"][valid].to(device)

        original_logits = model(original)
        modified_logits = model(modified)

        estimator.update(
            original_logits,
            modified_logits,
            labels
        )

    sensitivity = estimator.compute()

    counts = estimator.count.clone()

    insufficient = counts < min_pairs

    # Insufficient evidence:
    # default to base consistency weight.

    sensitivity[insufficient] = 0.0

    return sensitivity, counts, insufficient


# ======================================
# Dataset Smoke Test
# ======================================

def main():

    dataset = PairedDataset()

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,

        generator=torch.Generator().manual_seed(42)
    )

    batch = next(iter(loader))

    print("\nTotal samples:", len(dataset))

    print(
        "Original shape:",
        batch["original"].shape
    )

    print(
        "Modified shape:",
        batch["modified"].shape
    )

    print("Labels:", batch["label"])
    print("Valid pairs:", batch["valid"])

    rejected_index = next(
        (
            index
            for index, row in enumerate(dataset.rows)
            if row["valid"] != "True"
        ),
        None
    )

    if rejected_index is not None:

        item = dataset[rejected_index]

        assert torch.equal(
            item["original"],
            item["modified"]
        )

        assert not item["valid"]

    print("PASS: Rejected pair fallback")

    print("\nPAIRED DATASET TEST PASSED")


if __name__ == "__main__":

    main()
