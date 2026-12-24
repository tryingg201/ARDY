
import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from torch.utils.data import Dataset, DataLoader

from paired_dataset import (
    ROOT,
    DATASET,
    CACHE,
    read_image
)

from run_experiment import build_model


# ======================================
# Read Pinned Dataset Files
# ======================================

def git_read(commit, path):

    return subprocess.check_output(
        [
            "git",
            "show",
            f"{commit}:{path}"
        ],
        cwd=ROOT
    ).decode("utf-8-sig")


def load_manifest(commit, filename):

    content = git_read(
        commit,
        f"experiments/dataset/manifests/{filename}"
    )

    return list(
        csv.DictReader(io.StringIO(content))
    )


# ======================================
# Final Evaluation Dataset
# ======================================

class FinalDataset(Dataset):

    def __init__(
        self, rows, image_root, label_key,
        backbone="efficientnet_b0"
    ):

        self.backbone = backbone

        self.rows = rows
        self.image_root = image_root
        self.label_key = label_key

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image = read_image(
            self.image_root / row["path"], self.backbone
        )

        label = int(
            row[self.label_key]
        )

        return image, label


# ======================================
# Calculate Final Metrics
# ======================================

@torch.no_grad()
def collect_predictions(model, loader, device):

    model.eval()

    y_true = []
    y_pred = []

    for images, labels in loader:

        logits = model(
            images.to(device)
        )

        predictions = logits.argmax(dim=1)

        y_true.extend(
            labels.tolist()
        )

        y_pred.extend(
            predictions.cpu().tolist()
        )

    return y_true, y_pred


def save_results(
    y_true,
    y_pred,
    classes,
    output,
    external=False
):

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    all_ids = list(range(len(classes)))

    evaluation_ids = (
        sorted(set(y_true))
        if external
        else all_ids
    )

    metrics = {
        "samples": len(y_true),

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            labels=evaluation_ids,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            labels=evaluation_ids,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            labels=evaluation_ids,
            average="macro",
            zero_division=0
        ),

        "evaluated_classes": len(evaluation_ids),

        "prediction_classes": len(classes),

        "predictions_outside_evaluation_classes": sum(
            pred not in evaluation_ids
            for pred in y_pred
        )
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=evaluation_ids,
        target_names=[
            classes[i]
            for i in evaluation_ids
        ],
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=all_ids
    )

    pd.DataFrame(report).transpose().to_csv(
        output / "classification_report.csv"
    )

    pd.DataFrame(
        cm,
        index=classes,
        columns=classes
    ).to_csv(
        output / "confusion_matrix.csv"
    )

    pd.DataFrame({
        "class_id": all_ids,
        "class_name": classes
    }).to_csv(
        output / "class_legend.csv",
        index=False
    )

    with open(
        output / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=2)

    # Confusion matrix visualization

    fig, ax = plt.subplots(
        figsize=(11, 10)
    )

    chart = ax.imshow(
        cm,
        cmap="Blues"
    )

    ax.set_xticks(all_ids)
    ax.set_yticks(all_ids)

    ax.set_xlabel("Predicted Class ID")
    ax.set_ylabel("True Class ID")

    ax.set_title("Confusion Matrix")

    fig.colorbar(chart, ax=ax)

    plt.tight_layout()

    plt.savefig(
        output / "confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)

    print(json.dumps(metrics, indent=2))


# ======================================
# Main Evaluation
# ======================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint")

    parser.add_argument(
        "--plantdoc-dir",
        default=str(
            ROOT / "data" / "external" /
            "PlantDoc-Dataset"
        )
    )

    parser.add_argument(
        "--check-only",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.check_only and not args.checkpoint:

        parser.error(
            "A final trained checkpoint is required"
        )

    if args.check_only:

        with open(
            CACHE / "metadata.json",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        commit = metadata["dataset_commit"]

    else:

        checkpoint = torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=True
        )

        config = dict(checkpoint["config"])

        if "backbone" not in config:
            config["backbone"] = checkpoint["model_name"]

        if config["backbone"] not in (
            "efficientnet_b0", "mobilenet_v2"
        ):
            raise ValueError("Unsupported checkpoint backbone")

        if "dataset_commit" in config:
            commit = config["dataset_commit"]
        else:
            commit = "24f9065ba0e4323fd3611ae6bee306bdcfee536a"
            print(
                "WARNING: Original checkpoint has no embedded "
                "dataset commit. Using pinned evaluation dataset."
            )

    mapping = json.loads(
        git_read(
            commit,
            "experiments/dataset/class_mapping.json"
        )
    )

    classes = mapping["classes"]

    plantvillage = load_manifest(
        commit,
        "test_original.csv"
    )

    plantdoc = load_manifest(
        commit,
        "plantdoc_eval.csv"
    )

    # Check manifest consistency.

    assert len(classes) == 23

    assert all(
        row["is_augmented"] == "0"
        and row["split"] == "test"
        for row in plantvillage
    )

    assert all(
        classes[int(row["class_idx"])]
        == row["class"]
        for row in plantvillage
    )

    assert all(
        row["use_for_eval"] == "True"
        and row["shared"] == "True"
        for row in plantdoc
    )

    assert all(
        classes[int(row["mapped_class_idx"])]
        == row["mapped_class"]
        for row in plantdoc
    )

    print("PASS: Dataset class mapping")
    print("PlantVillage test samples:", len(plantvillage))
    print("PlantDoc evaluation samples:", len(plantdoc))

    print(
        "PlantDoc shared classes:",
        len(set(
            row["mapped_class_idx"]
            for row in plantdoc
        ))
    )

    if args.check_only:

        print("No test images evaluated")
        print("FINAL EVALUATION MANIFEST CHECK PASSED")

        return

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = build_model(
        config["backbone"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)

    output = (
        Path(args.checkpoint).resolve().parent
        / "final_evaluation"
    )

    datasets = [
        (
            "PlantVillage",

            FinalDataset(
                plantvillage,
                DATASET,
                "class_idx",
                backbone=config["backbone"]
            ),

            False
        ),

        (
            "PlantDoc",

            FinalDataset(
                plantdoc,
                Path(args.plantdoc_dir),
                "mapped_class_idx",
                backbone=config["backbone"]
            ),

            True
        )
    ]

    for name, dataset, external in datasets:

        print("\nEvaluating:", name)

        loader = DataLoader(
            dataset,
            batch_size=16,
            shuffle=False,
            num_workers=0
        )

        y_true, y_pred = collect_predictions(
            model,
            loader,
            device
        )

        save_results(
            y_true,
            y_pred,
            classes,
            output / name,
            external=external
        )

    print("\nFINAL EVALUATION COMPLETE")


if __name__ == "__main__":

    main()
