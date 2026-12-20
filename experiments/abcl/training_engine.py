
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import models

from losses import ABCLLoss
from paired_dataset import PairedDataset
from torchvision.ops import StochasticDepth


# ======================================
# Train One Epoch
# ======================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    max_steps=None
):

    model.train()

    # Keep BatchNorm running statistics fixed
    # during controlled fine-tuning.

    for module in model.modules():

        if isinstance(
            module,
            (
                nn.modules.batchnorm._BatchNorm,
                nn.modules.dropout._DropoutNd,
                StochasticDepth
            )
        ):
            module.eval()

    total_loss = 0.0
    total_classification = 0.0
    total_consistency = 0.0

    total_samples = 0
    total_pairs = 0

    correct = 0

    for step, batch in enumerate(loader):

        if max_steps is not None and step >= max_steps:
            break

        original = batch["original"].to(device)
        modified = batch["modified"].to(device)

        labels = batch["label"].to(device)
        valid = batch["valid"].to(device)

        optimizer.zero_grad(set_to_none=True)

        # E1: Original images only.

        if criterion.mode == "baseline":

            original_logits = model(original)

            result = criterion(
                original_logits,
                labels
            )

        # E2 / E3 / E4:
        # Process accepted pairs only.

        else:

            if valid.any():

                combined = torch.cat([
                    original,
                    modified[valid]
                ], dim=0)

                combined_logits = model(combined)

                batch_size = original.shape[0]

                original_logits = combined_logits[
                    :batch_size
                ]

                modified_logits = original_logits.clone()

                modified_logits[valid] = combined_logits[
                    batch_size:
                ]

            else:

                original_logits = model(original)
                modified_logits = original_logits

            result = criterion(
                original_logits,
                labels,
                modified_logits,
                valid_mask=valid
            )

        loss = result["loss"]

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        batch_size = labels.shape[0]

        total_loss += loss.item() * batch_size

        total_classification += (
            result["classification"].item()
            * batch_size
        )

        total_consistency += (
            result["consistency"].item()
            * batch_size
        )

        total_samples += batch_size

        total_pairs += result["valid_pairs"]

        predictions = original_logits.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        if (step + 1) % 20 == 0:

            print(
                f"Step {step + 1} | "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    if total_samples == 0:

        raise RuntimeError(
            "No training samples processed"
        )

    return {
        "loss": total_loss / total_samples,
        "classification_loss":
            total_classification / total_samples,
        "consistency_loss":
            total_consistency / total_samples,
        "accuracy":
            correct / total_samples,
        "samples": total_samples,
        "valid_pairs": total_pairs
    }


# ======================================
# Smoke Test: All Training Modes
# ======================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    dataset = PairedDataset()

    modes = [
        "baseline",
        "augmentation",
        "fixed",
        "adaptive"
    ]

    for mode in modes:

        print(f"\nTesting mode: {mode}")

        torch.manual_seed(42)

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(42)
        )

        # Random initialization for testing only.

        model = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.DEFAULT
        )

        model.classifier[1] = nn.Linear(
            model.last_channel,
            23
        )

        model = model.to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.0001
        )


        criterion = ABCLLoss(
            num_classes=23,
            mode=mode,
            lambda_0=1.0,
            alpha=2.0
        ).to(device)

        if mode == "adaptive":

            # Synthetic sensitivity scores
            # for software testing only.

            criterion.set_sensitivity(
                torch.linspace(0, 1, 23)
            )

        metrics = train_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            max_steps=1
        )

        print("Metrics:", metrics)
        print("PASS:", mode)

        del model
        del optimizer
        del criterion

        if device.type == "cuda":

            torch.cuda.empty_cache()

    print("\nALL TRAINING MODES PASSED")


if __name__ == "__main__":

    main()
