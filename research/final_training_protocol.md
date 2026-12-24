# ABCL Final Training Protocol

Date: 2026-12-24
Status: Frozen before final ABCL training

## Protocol Amendment

The original experimental protocol is retained for reference.
The final experiment uses controlled fine-tuning from existing
baseline checkpoints rather than full retraining from ImageNet.

This amendment reduces computational requirements while
maintaining controlled comparisons between ABCL variants.

## Dataset

- PlantVillage classes: 23
- Paired training samples: 2288
- Accepted background pairs: 1470
- Rejected pairs: 818
- Validation samples: 3887
- Internal test samples: 3887
- PlantDoc external samples: 1644
- PlantDoc mapped classes: 19

The frozen dataset manifests remain unchanged.
Test datasets must not be used for model selection.

## Training Configuration

- Backbone: EfficientNetB0
- Seeds: 0, 1, 2
- Initialization: corresponding trained baseline checkpoint
- Epochs: 5
- Batch size: 32, subject to GPU memory verification
- Optimizer: AdamW
- Learning rate: 0.0001
- Weight decay: 0.0001
- Base lambda: 1.0
- Alpha: 2.0
- Minimum accepted pairs per class: 10
- Selection metric: validation macro-F1

## Experimental Groups

| ID | Mode | Purpose |
|---|---|---|
| E0 | Original baseline | Reference performance |
| E1 | baseline | Additional fine-tuning control |
| E2 | augmentation | Background augmentation control |
| E3 | fixed | Fixed consistency regularization |
| E4 | matched_fixed | Matched average consistency strength |
| E5 | adaptive | Proposed ABCL method |
| E6 | permuted | Class-specific weight assignment control |

Each new mode is evaluated across three seeds.
Total new training runs: 18.

## Adaptive Weighting

Background sensitivity is estimated from the frozen baseline
checkpoint using accepted training pairs only.

Class weight = lambda * (1 + alpha * sensitivity).

Classes with fewer than 10 accepted pairs use the base weight.

The matched-fixed control uses the accepted-pair-frequency
weighted mean of adaptive weights.

The permuted control reassigns sensitivity among eligible
classes and rescales the additional weight component to match
the adaptive weighted mean while preserving fallback weights.

## Evaluation

- Internal PlantVillage performance
- External PlantDoc generalization
- Accuracy, macro precision, recall and F1
- Confusion matrices and per-class results
- Mean and standard deviation across three seeds

Background robustness evaluation must use held-out backgrounds
and must be reported separately if completed.

## Limitations

- Controlled fine-tuning is not equivalent to full retraining.
- Paired modes process more images per optimizer step.
- Three classes have insufficient accepted background pairs.
- Cached modified images were generated at an intermediate resolution.
- Matching average weights does not guarantee equal realized losses.
- The external manifest contains 19 mapped classes rather than
  the 18 stated in the original research protocol.
- Improvement claims require final evaluation evidence.
- Incomplete original protocol experiments must be disclosed.
