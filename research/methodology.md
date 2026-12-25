# Methodology and experimental design

This document describes the experiments as they are run. It follows the frozen amendment `research/final_training_protocol.md` and the code in `experiments/baselines/` and `experiments/abcl/`; every equation and number below was checked against that code and the frozen manifests. The original plan is kept unchanged in `research/experimental_protocol.md`; section 7 lists how the two differ and why. Experiment IDs (E0–E6) follow the amendment.

Results are reported separately (project `README.md`, *Key results*); this document only defines how they were obtained.

## 1. Data

| Set | File (in `experiments/dataset/manifests/` unless stated) | Images | Use |
|---|---|---|---|
| Training | `train.csv` | 24,473 | baseline training |
| Fine-tuning subset | `runs/abcl/pair_cache/pair_manifest.csv` (copy in `experiments/abcl/evidence/`) | 2,288 | E1–E6 fine-tuning and sensitivity estimation |
| Validation | `val_original.csv` | 3,887 | checkpoint and backbone selection only |
| Internal test | `test_original.csv` | 3,887 | internal results |
| External test | `plantdoc_eval.csv` | 1,644 | real-world results, 19 shared classes |

- All PlantVillage splits are grouped by source leaf, so no leaf, rotated or flipped copy, or identical file appears in two splits (verified with `python -m evaluation check-split`). The validation and test sets contain no pre-augmented copies; they have the same size (3,887 each) but share no image. The fine-tuning code checks the SHA-256 of `train.csv` against the one recorded with the pair cache.
- PlantDoc is never used for training, model selection or weight estimation. The external set keeps one copy of each duplicated photo and drops photos with conflicting labels.
- **Fine-tuning subset.** From `train.csv`, one original (non-augmented) image is drawn per leaf group, at most 100 per class, with seed 42. That gives 2,288 images: 100 for 22 classes and 88 for Potato healthy. This is 9.3% of the training split.

## 2. Baseline models (E0)

MobileNetV2 and EfficientNetB0 (torchvision, ImageNet weights), with the classifier replaced by a 23-way linear layer.

- **Input:** bilinear resize to 224×224. EfficientNetB0 uses ImageNet mean/std normalisation; MobileNetV2 uses x·2 − 1. Training augmentation: horizontal flip (p = 0.5), rotation ±15°, brightness and contrast ±0.15.
- **Stage 1:** 5 epochs, classifier only, learning rate 1e-3.
- **Stage 2:** up to 15 epochs with the last 25% of the feature blocks unfrozen. Learning rates 1e-4 (backbone) and 3e-4 (classifier), cosine schedule, early stopping after 5 epochs without improvement.
- **Common settings:** AdamW with weight decay 1e-4, batch size 32, cross-entropy, BatchNorm statistics frozen, seeds 0, 1 and 2, checkpoint chosen by validation macro-F1. That is 6 runs.
- **Backbone selection:** EfficientNetB0 was selected on **validation** macro-F1. The test sets played no part in this choice.

## 3. Background pairs

For each image x in the fine-tuning subset, one modified view x̃ is generated once and cached:

1. **Masking.** Resize to 256×256. Build two leaf masks, one from colour segmentation and one from GrabCut. The pair is accepted only if the masks agree, with IoU ≥ 0.55.
2. **Replacement.** The union of the masks is hole-filled and dilated by 3 px, so leaf edges are protected. Only background regions touching the image border are replaced, and only if they cover 10–85% of the image. The new background is a uniform colour (each channel drawn from 45–215) plus Gaussian noise (σ = 10), with a deterministic per-image seed.
3. **Outcome.** 1,470 of the 2,288 images are accepted (64.2%). 482 are rejected for a missing mask and 336 for low mask agreement. A rejected image is still used for training, as an ordinary image without a pair.

Acceptance differs strongly by class. Among 20 classes it ranges from 36% (Tomato healthy) to 97% (Tomato mosaic virus), while three maize classes fall below the minimum of 10 accepted pairs: Corn Cercospora (5), Corn Northern Leaf Blight (5) and Corn healthy (0).

## 4. Loss functions

Notation:
- A batch B holds N images; V ⊆ B is the set with an accepted pair.
- p_i = softmax(f(x_i)) and q_i = softmax(f(x̃_i)) are the model's predictions on the original and modified view; y_i is the label.
- CE is cross-entropy.
- JS is the Jensen–Shannon divergence (natural logarithm, so 0 ≤ JS ≤ ln 2):

```
JS(p, q) = ½ KL(p ‖ m) + ½ KL(q ‖ m),   m = (p + q) / 2
```

**Classification term (all paired modes).** Each original image counts once. For a paired image, its original and modified CE are averaged:

```
L_cls = (1/N) [ Σ_{i∈B∖V} CE(p_i, y_i)  +  Σ_{i∈V} ½ (CE(p_i, y_i) + CE(q_i, y_i)) ]
```

**Consistency term.** Normalised by N, the batch size, and not by |V|:

```
L_cons = (1/N) Σ_{i∈V} w_{y_i} · JS(p_i, q_i)
```

| ID | Mode | Loss | Class weight w_c |
|---|---|---|---|
| E1 | baseline | (1/N) Σ_{i∈B} CE(p_i, y_i), pairs ignored | n/a |
| E2 | augmentation | L_cls | n/a |
| E3 | fixed | L_cls + L_cons | w_c = λ₀ = 1 |
| E4 | matched_fixed | L_cls + L_cons | w_c = λ̄ for every class (below) |
| E5 | adaptive (ABCL) | L_cls + L_cons | w_c = λ₀ (1 + α s_c) |
| E6 | permuted | L_cls + L_cons | w_c = λ₀ (1 + α s′_c) |

with λ₀ = 1 and α = 2.

This is the structure of Miloudi et al. (2026, Eq. 4): two cross-entropy terms plus a softmax-consistency penalty. Our version differs in three ways: (i) the penalty is JS, not squared L2; (ii) the two CE terms are averaged per paired image; (iii) the weight depends on the class.

## 5. Background sensitivity and class weights

**Sensitivity.** For each seed, the corresponding E0 checkpoint is frozen and run on the accepted pairs of the fine-tuning subset. Training images only, so no validation or test images are involved:

```
s_c = (1/n_c) Σ_{i∈V, y_i=c} JS(p_i, q_i) / ln 2   ∈ [0, 1]
```

Here n_c is the number of accepted pairs in class c. If n_c < 10, then s_c = 0 and the class keeps the base weight w_c = λ₀; this applies to the three maize classes above. The other 20 classes get weights in [1, 3].

**E4 (matched_fixed).** One weight for all classes, equal to the pair-weighted mean of the E5 weights:

```
λ̄ = Σ_c n_c · λ₀(1 + α s_c) / Σ_c n_c
```

So E4 and E5 apply the same *average* weight per accepted pair. They differ only in how that weight is spread across classes. E3 (λ₀ = 1) applies less than the E5 average, because λ̄ ≥ 1.

**E6 (permuted).** The eligible classes (n_c ≥ 10) are put in a random order (seed + 1000) and each class takes the sensitivity of the class one position before it in that order. This is a cyclic shift, so no class keeps its own value. The permuted values are then multiplied by one common factor so that Σ_c n_c w′_c = Σ_c n_c w_c, and the fallback classes stay at λ₀ (both checked by assertions in the code). E6 thus keeps the same average weight and nearly the same set of weights as E5, but breaks their link to the measured sensitivity.

## 6. Fine-tuning (E1–E6)

- **Initialisation:** each run starts from the E0 EfficientNetB0 checkpoint of the same seed.
- **Data:** the 2,288-image fine-tuning subset (section 1), no other augmentation.
- **Optimisation:** 5 epochs, AdamW (learning rate 1e-4, weight decay 1e-4, constant), all parameters trainable, BatchNorm statistics frozen, gradient-norm clipping at 5, batch size 32.
- **Checkpoint:** the epoch with the best **validation** macro-F1.
- **Runs:** 6 modes × 3 seeds = 18, plus the 6 E0 runs.
- **Logging:** every run stores its configuration, checkpoint SHA-256, dataset commit, sensitivity values, pair counts and effective class weights.

## 7. Differences from the original protocol

| Aspect | Original plan (`experimental_protocol.md`) | Final design | What it changes |
|---|---|---|---|
| Training regime | Each configuration trained from ImageNet | 5-epoch fine-tuning from the same-seed E0 checkpoint | Measures the effect of an extra fine-tuning stage, not of training with ABCL from the start |
| Data for consistency | Whole training split | 2,288-image subset (9.3%), 1,470 pairs | Consistency acts on fewer, class-balanced images |
| Reference for comparisons | Standard training E0 | E1, plain fine-tuning on the same subset | Separates the effect of the loss from the effect of further fine-tuning |
| Weight formula | (s_c/s̄)^γ, clipped to [0.25, 4], normalised to mean 1 | λ₀(1 + α s_c), range [1, 3], not normalised | Equal average strength is obtained through the E4 control instead of normalisation |
| Calibration data | 20% of training groups, held out from fine-tuning | The same accepted pairs used for fine-tuning | Sensitivity is in-sample (still training data only) |
| λ / α | λ = 1 plus a λ tuned on validation | λ₀ = 1, α = 2, no tuning | Results hold for these values only |
| Controls | Background augmentation, generic augmentation consistency, fixed, frequency-weighted | Baseline fine-tuning, background augmentation, fixed, matched fixed, permuted | Generic augmentation consistency and frequency-weighted consistency are not run |
| Ablations | A1–A7 | A1 (permuted) = E6; A4 (strength) via E3 vs E4 | A2, A3, A5, A6, A7 are not run |
| Background synthesis | Solid colour, noise and blurred natural textures; feathered edges; several views | Uniform colour + Gaussian noise; dilated mask; one fixed view per image | The training shift is narrower than PlantDoc's natural backgrounds |
| Background test set | 3 held-out backgrounds per test image, main metric | 3 new textured backgrounds on 138 accepted test images (414 pairs), reported next to PlantDoc | Smaller set, limited to images the masking accepts |
| Second backbone | Optional (E6 in the old numbering) | Not run | Findings apply to EfficientNetB0 only |
| External classes | 18 | 19 (frozen manifest); 18 and 15 also reported | See section 9 |
| Runs | 21, plus up to 6 | 18, plus the 6 baselines | |

## 8. Evaluation

All classification metrics come from `python -m evaluation`. The PyTorch preprocessing in the evaluator is identical to the training code (maximum tensor difference 0.0 on samples from all 23 classes).

- **Internal** (`test_original.csv`, 23 classes): accuracy, macro precision, macro recall, **macro F1 (primary)**, balanced accuracy, per-class P/R/F1, confusion matrices, top confusions.
- **External** (`plantdoc_eval.csv`, 19 classes): the same metrics, under two protocols. `full` takes the argmax over all 23 outputs, so a prediction outside the 19 classes counts as wrong. `restricted` takes the argmax over the 19 classes only.
- **Domain gap:** the metric on internal test images of the same 19 classes minus the metric on PlantDoc, both absolute and relative.
- **Across seeds:** mean ± standard deviation over seeds 0–2.
- **Paired comparisons** (same seed, same images): exact McNemar test, and a paired bootstrap of Δ macro-F1 (1,000 resamples; internal images are resampled by leaf group).
- **Sensitivity estimates:** s_c per class and seed, with the rank correlation between seeds, to show whether the weights are stable.
- **Background robustness** (`experiments/abcl/generate_robustness_pairs.py`, `background_robustness.py`):
  - **Images:** 230 internal test images (10 per class, one per leaf group, seed 20261224). The code asserts that their groups appear in neither the training nor the validation split.
  - **Masks:** the same masking and acceptance rules as in section 3, applied without resampling; 138 images are accepted.
  - **Backgrounds:** every accepted image gets three new backgrounds (soil, vegetation and neutral grey), each with fine noise (σ = 8) plus coarse 16×16 noise (σ = 18), so 414 pairs. These are new background instances with a texture not used in training.
  - **Metrics:** accuracy on the original and modified images, accuracy drop, prediction flip rate, mean JS / ln 2, and the drop in true-class probability, for all 24 checkpoints. `python -m evaluation consistency` computes the same quantities from predictions files.

**Comparisons and decision rule (fixed before training).**
1. E5 vs **E4** tests whether *spreading* the same average consistency by class helps.
2. E5 vs **E6** tests whether the *assignment* by measured sensitivity matters.
3. E5 vs E1, E3/E4 vs E2, and E2 vs E1 place the effect against fine-tuning alone and augmentation alone.

ABCL is reported as an improvement only if, against E4:
- PlantDoc macro-F1 (19 classes, `full`) is higher on the mean of the 3 seeds, **and** the paired-bootstrap 95% CI of Δ excludes 0 in at least 2 of the 3 seeds; and
- internal macro-F1 falls by no more than 1 point; and
- E6 scores below E5 on the same measure.

Otherwise the outcome is reported as no significant difference, with all measured numbers.

## 9. Shared classes: 18 or 19

The frozen external manifest maps 19 PlantDoc classes. The earlier research text counted 18 because it set aside *Tomato two spotted spider mites leaf*, which has only **2** PlantDoc images. The primary external score uses all **19 classes**, matching the frozen manifest and `experiments/abcl/final_evaluation.py`.

With 2 images, one correct prediction more or less moves that class's F1 in large steps (for example between 0, 0.67 and 1 when no other image is predicted as spider mites), so it can change a 19-class macro-F1 by up to 1/19 ≈ 5.3 points. The evaluator therefore also reports the 18-class score (without it) and a 15-class disease-only score (without the three "healthy" classes mapped to generic PlantDoc leaf folders). A conclusion is treated as robust only if it holds for the 19- and 18-class scores alike.

## 10. Limitations

1. **Fine-tuning, not retraining.** E1–E6 add 5 epochs on 9.3% of the training data to a converged baseline. A small effect here does not show what ABCL would do if used from the start.
2. **Unequal images per step.** Paired modes make up to 1,470 extra forward passes per epoch. E2 controls for the extra images, but not for their exact gradient weight.
3. **Uneven pair coverage.** Acceptance ranges from 0% to 97% by class, so the realised consistency per class is roughly w_c × the acceptance rate, in every consistency mode. The three maize classes get almost no pairs and only the fallback weight. Two of them (Corn gray leaf spot, 63 images; Corn leaf blight, 181 images) are PlantDoc classes, so maize results on PlantDoc say little about adaptive weighting. In those classes E4 actually applies a *higher* weight than E5.
4. **Synthetic backgrounds.** A uniform colour with mild noise is a narrow stand-in for PlantDoc's soil, hands, foliage and lighting. Each image has a single fixed modified view, which the model can learn to match.
5. **Imperfect masks.** Masks keep a 3-px protected border and sometimes shadows or pieces of the old background, so the modified view still carries some of the original context. Pair acceptance is not a measure of segmentation accuracy.
6. **Extra view differences.** Modified views pass through a 256×256 cache and PNG encoding before the 224×224 resize; originals are resized directly. Part of the consistency term therefore also targets resolution differences, not only background.
7. **In-sample, single-view sensitivity.** s_c is measured on the same pairs used for training, with one view per image and 36–97 pairs per eligible class. Its sampling noise is shown only through its agreement across the three seeds.
8. **Matching average weights ≠ equal losses.** E4 and E5 match the mean weight per pair, not the realised consistency loss, because JS values differ by class.
9. **Fixed hyperparameters.** λ₀ = 1 and α = 2 were not tuned, and the distance (JS) is fixed. Results hold for these values only.
10. **Missing controls.** Generic augmentation consistency (the strongest control in Miloudi et al.), frequency-weighted consistency (SCL-style), and the γ, dynamic-weight, distance and feature-level ablations were not run. A gain over E4 and E6 therefore cannot exclude that ordinary augmentation consistency would do as well.
11. **Low statistical power.** Three seeds, all fine-tuned from their own baseline, give limited power. Small differences will often be inconclusive.
12. **One backbone.** ABCL is tested on EfficientNetB0 only.
13. **Noisy external set.** PlantDoc is small and partly noisy (generic "leaf" folders, web images), and one class has only 2 images (section 9).
14. **Small, selected robustness set.** The background-robustness test uses 138 of 230 sampled test images: only those the masking accepts, which may be the easier-to-segment leaves. It reuses the training masking pipeline, so mask artefacts are shared, and its backgrounds are still synthetic. It measures in-distribution background shift, not field conditions.
15. **Baseline provenance.** The original E0 checkpoints do not store the dataset commit. They are evaluated against the pinned frozen manifests (commit `24f9065b`), with an explicit warning from the evaluator, which is less complete provenance than the E1–E6 runs.
