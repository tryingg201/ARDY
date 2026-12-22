
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
import yaml

from experiments.baselines.data.dataset import PlantDiseaseDataset
from experiments.baselines.models.classifiers import build_model


ROOT = Path("/content/ARDY")
DATASET_ROOT = ROOT / "plant_doctor" / "Dataset"
CONFIG_PATH = ROOT / "experiments/baselines/configs/baseline.yaml"
RUNS_ROOT = Path("/content/drive/MyDrive/ARDY_Backup/runs")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def set_batchnorm_eval(module):
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.eval()


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    model.apply(set_batchnorm_eval)

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_predictions = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return total_loss / total_samples, macro_f1


def configure_stage(model, stage, unfreeze_fraction):
    for parameter in model.parameters():
        parameter.requires_grad = False

    if stage == 1:
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True

    elif stage == 2:
        feature_blocks = list(model.features.children())
        number_to_unfreeze = max(
            1, int(np.ceil(len(feature_blocks) * unfreeze_fraction))
        )

        for block in feature_blocks[-number_to_unfreeze:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

        for parameter in model.classifier.parameters():
            parameter.requires_grad = True

        print(
            f"Stage 2: unfroze top "
            f"{number_to_unfreeze}/{len(feature_blocks)} feature blocks"
        )


def train_run(model_name, seed):
    config = load_config()
    training = config["training"]
    optimizer_config = config["optimizer"]

    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nModel: {model_name} | Seed: {seed} | Device: {device}")

    train_dataset = PlantDiseaseDataset(
        CONFIG_PATH.parent.parent.parent / "configs" / "unused"
        if False else "/content/ardy_manifests/train.csv",
        DATASET_ROOT,
        model_name,
        augment=True
    )

    val_dataset = PlantDiseaseDataset(
        "/content/ardy_manifests/val_original.csv",
        DATASET_ROOT,
        model_name,
        augment=False
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=training["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=training["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    model = build_model(
        model_name,
        num_classes=config["experiment"]["num_classes"],
        pretrained=True
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    history = []
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    run_dir = RUNS_ROOT / f"{model_name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: train classifier with frozen backbone.
    configure_stage(model, 1, training["unfreeze_last_fraction"])

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=optimizer_config["stage1_classifier_lr"],
        weight_decay=optimizer_config["weight_decay"]
    )

    stage1_epochs = training["stage1_epochs"]

    for epoch in range(1, stage1_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_f1 = evaluate(
            model, val_loader, criterion, device
        )

        record = {
            "epoch": epoch,
            "stage": 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1
        }
        history.append(record)

        print(
            f"Epoch {epoch}/{training['max_epochs']} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val macro-F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_val_f1": best_val_f1,
                "config": config,
                "seed": seed,
                "model_name": model_name
            }, run_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

    # Stage 2: fine-tune the top backbone blocks and classifier.
    configure_stage(
        model, 2, training["unfreeze_last_fraction"]
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for name, p in model.named_parameters()
                    if p.requires_grad and not name.startswith("classifier.")
                ],
                "lr": optimizer_config["stage2_backbone_lr"]
            },
            {
                "params": model.classifier.parameters(),
                "lr": optimizer_config["stage2_classifier_lr"]
            }
        ],
        weight_decay=optimizer_config["weight_decay"]
    )

    remaining_epochs = training["stage2_max_epochs"]

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=remaining_epochs
    )

    for stage_epoch in range(1, remaining_epochs + 1):
        epoch = stage1_epochs + stage_epoch

        if epochs_without_improvement >= training["early_stopping_patience"]:
            print(f"Early stopping at epoch {epoch - 1}")
            break

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_f1 = evaluate(
            model, val_loader, criterion, device
        )

        scheduler.step()

        record = {
            "epoch": epoch,
            "stage": 2,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_f1
        }
        history.append(record)

        print(
            f"Epoch {epoch}/{training['max_epochs']} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val macro-F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_val_f1": best_val_f1,
                "config": config,
                "seed": seed,
                "model_name": model_name
            }, run_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

    result = {
        "model_name": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "epochs_completed": len(history)
    }

    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    with open(run_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\nCompleted:", result)
    return result


if __name__ == "__main__":
    for model_name in ["mobilenet_v2", "efficientnet_b0"]:
        for seed in [0, 1, 2]:
            train_run(model_name, seed)
