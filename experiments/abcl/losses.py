
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================
# Jensen-Shannon Divergence
# =========================================

def js_divergence(logits_a, logits_b):

    log_p = F.log_softmax(
        logits_a.float(), dim=1
    )

    log_q = F.log_softmax(
        logits_b.float(), dim=1
    )

    log_m = torch.logaddexp(
        log_p, log_q
    ) - math.log(2.0)

    kl_p = (
        log_p.exp() * (log_p - log_m)
    ).sum(dim=1)

    kl_q = (
        log_q.exp() * (log_q - log_m)
    ).sum(dim=1)

    js = 0.5 * (kl_p + kl_q)

    return js.clamp_min(0.0)


# =========================================
# Estimate Class Background Sensitivity
# =========================================

class BackgroundSensitivity:

    def __init__(self, num_classes):

        self.num_classes = num_classes

        self.total = torch.zeros(
            num_classes,
            dtype=torch.float64
        )

        self.count = torch.zeros(
            num_classes,
            dtype=torch.long
        )

    @torch.no_grad()
    def update(
        self,
        original_logits,
        modified_logits,
        labels,
        valid_mask=None
    ):

        if valid_mask is not None:

            valid_mask = valid_mask.to(
                device=labels.device,
                dtype=torch.bool
            )

            original_logits = original_logits[
                valid_mask
            ]

            modified_logits = modified_logits[
                valid_mask
            ]

            labels = labels[valid_mask]

        if labels.numel() == 0:
            return

        scores = js_divergence(
            original_logits,
            modified_logits
        )

        # Normalize Jensen-Shannon scores
        # to the interval [0, 1]

        scores = (
            scores / math.log(2.0)
        ).clamp(0.0, 1.0)

        labels = labels.detach().cpu().long()
        scores = scores.detach().cpu().double()

        self.total += torch.bincount(
            labels,
            weights=scores,
            minlength=self.num_classes
        )

        self.count += torch.bincount(
            labels,
            minlength=self.num_classes
        )

    def compute(self):

        sensitivity = self.total / (
            self.count.clamp_min(1)
        )

        return sensitivity.float()


# =========================================
# ABCL Loss Function
# =========================================

class ABCLLoss(nn.Module):

    def __init__(
        self,
        num_classes=23,
        mode="adaptive",
        lambda_0=1.0,
        alpha=2.0
    ):

        super().__init__()

        allowed_modes = (
            "baseline",
            "augmentation",
            "fixed",
            "adaptive"
        )

        if mode not in allowed_modes:

            raise ValueError(
                f"Unknown mode: {mode}"
            )

        if lambda_0 < 0 or alpha < 0:
            raise ValueError(
                "lambda_0 and alpha must be non-negative"
            )

        self.num_classes = num_classes
        self.mode = mode

        self.lambda_0 = lambda_0
        self.alpha = alpha

        self.register_buffer(
            "sensitivity",
            torch.zeros(num_classes)
        )

    def set_sensitivity(self, values, allow_scaled=False):

        values = torch.as_tensor(
            values,
            dtype=self.sensitivity.dtype,
            device=self.sensitivity.device
        )

        if values.shape != self.sensitivity.shape:

            raise ValueError(
                "Invalid sensitivity shape"
            )

        if not torch.isfinite(values).all():

            raise ValueError(
                "Sensitivity contains invalid values"
            )

        if allow_scaled:
            if (values < 0).any():
                raise ValueError("Negative scaled sensitivity")

            self.sensitivity.copy_(values)
        else:
            self.sensitivity.copy_(
                values.clamp(0.0, 1.0)
            )

    def class_weights(self):

        if self.mode == "adaptive":

            return self.lambda_0 * (
                1.0 + self.alpha * self.sensitivity
            )

        return torch.full_like(
            self.sensitivity,
            self.lambda_0
        )

    def forward(
        self,
        original_logits,
        labels,
        modified_logits=None,
        valid_mask=None
    ):

        labels = labels.long()

        original_ce = F.cross_entropy(
            original_logits,
            labels,
            reduction="none"
        )

        zero = original_logits.new_zeros(())

        # E1: Standard baseline

        if (
            self.mode == "baseline"
            or modified_logits is None
        ):

            classification = original_ce.mean()

            return {
                "loss": classification,
                "classification": classification,
                "consistency": zero,
                "valid_pairs": 0
            }

        if original_logits.shape != modified_logits.shape:

            raise ValueError(
                "Original and modified logits must match"
            )

        if valid_mask is None:

            valid_mask = torch.ones(
                labels.shape[0],
                device=labels.device,
                dtype=torch.bool
            )

        else:

            valid_mask = valid_mask.to(
                device=labels.device,
                dtype=torch.bool
            )

        valid_count = int(valid_mask.sum().item())

        # If no reliable background pairs exist,
        # use original images only.

        if valid_count == 0:

            classification = original_ce.mean()

            return {
                "loss": classification,
                "classification": classification,
                "consistency": zero,
                "valid_pairs": 0
            }

        original_valid = original_logits[valid_mask]
        modified_valid = modified_logits[valid_mask]
        valid_labels = labels[valid_mask]

        modified_ce = F.cross_entropy(
            modified_valid,
            valid_labels,
            reduction="none"
        )

        # Every original training example
        # retains its contribution.

        classification = (
            original_ce.sum()
            + 0.5 * (
                modified_ce
                - original_ce[valid_mask]
            ).sum()
        ) / labels.numel()

        # E2: Background augmentation only

        if self.mode == "augmentation":

            return {
                "loss": classification,
                "classification": classification,
                "consistency": zero,
                "valid_pairs": valid_count
            }

        # E3 / E4: Consistency learning

        js_scores = js_divergence(
            original_valid,
            modified_valid
        )

        weights = self.class_weights()[
            valid_labels
        ]

        weighted_consistency = (
            weights * js_scores
        ).sum() / labels.numel()

        total_loss = (
            classification
            + weighted_consistency
        )

        return {
            "loss": total_loss,
            "classification": classification,
            "consistency": weighted_consistency,
            "valid_pairs": valid_count
        }
