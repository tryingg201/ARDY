
import argparse
import hashlib
from pathlib import Path
import csv
import json
import random
import subprocess
from datetime import datetime

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from torch.utils.data import (
    Dataset,
    DataLoader,
    Subset
)

from torchvision import models

from losses import ABCLLoss

from paired_dataset import (
    ROOT,
    DATASET,
    PairedDataset,
    read_image,
    estimate_sensitivity
)

from training_engine import train_epoch


NUM_CLASSES = 23


# ======================================
# Reproducibility
# ======================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ======================================
# Model Definition
# ======================================

def build_model(backbone):

    if backbone == "mobilenet_v2":

        return models.mobilenet_v2(
            weights=None,
            num_classes=NUM_CLASSES
        )

    if backbone == "efficientnet_b0":

        return models.efficientnet_b0(
            weights=None,
            num_classes=NUM_CLASSES
        )

    raise ValueError(
        f"Unknown backbone: {backbone}"
    )


# ======================================
# Load Baseline Checkpoint
# ======================================

def load_checkpoint(model, path):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" in checkpoint:

        state = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:

        state = checkpoint["state_dict"]

    else:

        state = checkpoint

    model.load_state_dict(
        state,
        strict=True
    )

    print("Baseline checkpoint loaded:", path)


# ======================================
# Validation Dataset
# ======================================

class EvaluationDataset(Dataset):

    def __init__(
        self,
        commit,
        split="val_original",
        backbone="efficientnet_b0"
    ):

        self.backbone = backbone

        if split not in (
            "val_original",
            "test_original"
        ):

            raise ValueError(
                "Invalid evaluation split"
            )

        manifest = subprocess.check_output(
            [
                "git",
                "show",
                f"{commit}:experiments/dataset/"
                f"manifests/{split}.csv"
            ],
            cwd=ROOT
        ).decode("utf-8-sig")

        self.rows = list(
            csv.DictReader(
                manifest.splitlines()
            )
        )

        assert all(
            row["is_augmented"] == "0"
            for row in self.rows
        )

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image = read_image(
            DATASET / row["path"], self.backbone
        )

        return image, int(row["class_idx"])


# ======================================
# Evaluation Metrics
# ======================================

@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    all_labels = []
    all_predictions = []

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)

        loss = torch.nn.functional.cross_entropy(
            logits,
            labels
        )

        predictions = logits.argmax(dim=1)

        total_loss += (
            loss.item() * labels.shape[0]
        )

        total_samples += labels.shape[0]

        all_labels.extend(
            labels.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

    class_ids = list(range(NUM_CLASSES))

    return {
        "loss": total_loss / total_samples,

        "accuracy": accuracy_score(
            all_labels,
            all_predictions
        ),

        "precision_macro": precision_score(
            all_labels,
            all_predictions,
            labels=class_ids,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            all_labels,
            all_predictions,
            labels=class_ids,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            all_labels,
            all_predictions,
            labels=class_ids,
            average="macro",
            zero_division=0
        ),

        "confusion_matrix": confusion_matrix(
            all_labels,
            all_predictions,
            labels=class_ids
        ).tolist(),

        "samples": total_samples
    }


# ======================================
# Experiment Configuration
# ======================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backbone",
        choices=[
            "mobilenet_v2",
            "efficientnet_b0"
        ],
        default="mobilenet_v2"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "baseline",
            "augmentation",
            "fixed",
            "adaptive",
            "matched_fixed",
            "permuted"
        ],
        default="adaptive"
    )

    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--weight-decay", type=float, default=0.0001)

    parser.add_argument(
        "--epochs",
        type=int,
        default=3
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001
    )

    parser.add_argument(
        "--lambda-0",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.smoke and not args.checkpoint:

        parser.error(
            "A trained baseline checkpoint is required"
        )

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    train_dataset = PairedDataset(backbone=args.backbone)

    commit = train_dataset.metadata["dataset_commit"]

    val_dataset = EvaluationDataset(
        commit,
        split="val_original",
        backbone=args.backbone
    )

    if args.smoke:

        val_dataset = Subset(
            val_dataset,
            range(min(32, len(val_dataset)))
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(
            args.seed
        )
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    model = build_model(args.backbone)

    if args.checkpoint:

        load_checkpoint(
            model,
            args.checkpoint
        )

    model = model.to(device)

    # Both adaptive and matched_fixed use
    # sensitivity from the same frozen baseline.

    sens = torch.zeros(NUM_CLASSES)

    counts = torch.zeros(
        NUM_CLASSES,
        dtype=torch.long
    )

    insufficient = torch.ones(
        NUM_CLASSES,
        dtype=torch.bool
    )

    lambda_value = args.lambda_0

    if args.mode in (
        "adaptive",
        "matched_fixed",
        "permuted"
    ):

        if args.smoke:

            # Synthetic values: software test only

            sens = torch.linspace(
                0, 1, NUM_CLASSES
            )

        else:

            sensitivity_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0
            )

            sens, counts, insufficient = estimate_sensitivity(
                model,
                sensitivity_loader,
                device
            )

        if args.mode == "matched_fixed":

            weights = args.lambda_0 * (
                1.0 + args.alpha * sens
            )

            if counts.sum() > 0:

                lambda_value = (
                    (weights * counts).sum()
                    / counts.sum()
                ).item()

    original_sens = sens.clone()
    permutation = torch.arange(NUM_CLASSES)

    if args.mode == "permuted":
        eligible = torch.where(~insufficient)[0]

        if args.smoke:
            eligible = torch.arange(NUM_CLASSES)

        if len(eligible) < 2:
            raise RuntimeError("Not enough eligible classes")

        generator = torch.Generator().manual_seed(args.seed + 1000)
        order = eligible[torch.randperm(len(eligible), generator=generator)]
        permutation[order] = order.roll(1)
        sens = sens[permutation]

        if torch.equal(sens, original_sens):
            raise RuntimeError("Permutation did not change sensitivity")

        if not args.smoke:
            original_mass = (original_sens * counts).sum()
            permuted_mass = (sens * counts).sum()

            if permuted_mass.item() <= 0:
                raise RuntimeError("Invalid permuted sensitivity mass")

            scale = original_mass / permuted_mass

            sens = sens * scale

            original_weights = 1.0 + args.alpha * original_sens
            permuted_weights = 1.0 + args.alpha * sens

            assert torch.allclose(
                (original_weights * counts).sum(),
                (permuted_weights * counts).sum(),
                rtol=1e-6,
                atol=1e-6
            )

            assert (sens[insufficient] == 0).all()

            lambda_value = args.lambda_0

    criterion_mode = (
        "fixed"
        if args.mode == "matched_fixed"
        else "adaptive" if args.mode == "permuted" else args.mode
    )

    criterion = ABCLLoss(
        mode=criterion_mode,
        lambda_0=lambda_value,
        alpha=args.alpha
    ).to(device)

    criterion.set_sensitivity(
        sens,
        allow_scaled=(args.mode == "permuted")
    )

    if args.mode == "permuted" and not args.smoke:
        effective = criterion.class_weights().detach().cpu()

        target = args.lambda_0 * (
            1.0 + args.alpha * original_sens
        )

        assert torch.allclose(
            (effective * counts).sum(),
            (target * counts).sum(),
            rtol=1e-6,
            atol=1e-6
        ), "Effective weight matching failed"

        assert torch.allclose(
            effective[insufficient],
            torch.full_like(
                effective[insufficient],
                args.lambda_0
            )
        ), "Insufficient class fallback changed"

        print("PASS: Effective permuted weight matching")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    set_seed(args.seed)

    # ======================================
    # Smoke Test Only
    # ======================================

    if args.smoke:

        print("\nSMOKE TEST ONLY")
        print("Not an official research experiment")

        training = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            max_steps=1
        )

        validation = evaluate(
            model,
            val_loader,
            device
        )

        print("Training loss:", training["loss"])
        print("Validation samples:", validation["samples"])
        print("Confusion matrix size:", len(
            validation["confusion_matrix"]
        ))

        print("EXPERIMENT RUNNER SMOKE TEST PASSED")

        return

    # ======================================
    # Official Experiment
    # ======================================

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output = (
        (args.output_dir or ROOT / "runs" / "abcl" / "experiments")
        / f"{args.backbone}_{args.mode}_seed{args.seed}_{timestamp}"
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    config = vars(args).copy()
    config["output_dir"] = str(output.parent)
    config["checkpoint_sha256"] = hashlib.sha256(
        Path(args.checkpoint).read_bytes()
    ).hexdigest()
    config["original_sensitivity"] = original_sens.tolist()
    config["permutation"] = permutation.tolist()
    config["effective_class_weights"] = (
        criterion.class_weights().detach().cpu().tolist()
    )

    config.update({
        "dataset_commit": commit,
        "manifest_sha256":
            train_dataset.metadata["manifest_sha256"],
        "training_samples": len(train_dataset),
        "validation_samples": len(val_dataset),
        "actual_lambda": lambda_value,
        "sensitivity": sens.tolist(),
        "sensitivity_counts": counts.tolist(),
        "insufficient_pairs": insufficient.tolist()
    })

    with open(
        output / "config.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(config, file, indent=2)

    best_f1 = -1.0
    history = []

    for epoch in range(args.epochs):

        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        val_metrics = evaluate(
            model,
            val_loader,
            device
        )

        record = {
            "epoch": epoch + 1,
            "training": train_metrics,
            "validation": val_metrics
        }

        history.append(record)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_metrics['f1_macro']:.4f}",
            flush=True
        )

        if val_metrics["f1_macro"] > best_f1:

            best_f1 = val_metrics["f1_macro"]

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "epoch":
                        epoch + 1,

                    "best_val_f1":
                        best_f1,

                    "config":
                        config
                },
                output / "best_model.pt"
            )

            with open(
                output / "best_validation.json",
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    val_metrics,
                    file,
                    indent=2
                )

        with open(
            output / "history.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                history,
                file,
                indent=2
            )

    print("\nEXPERIMENT COMPLETE")
    print("Best validation F1:", best_f1)
    print("Output:", output)


if __name__ == "__main__":

    main()
