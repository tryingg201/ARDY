# Experimental protocol and ablation design

This is the original experimental plan. The experiments that were run follow the amendment in `research/final_training_protocol.md`; `research/methodology.md` describes the final design and lists every difference from this plan (section 7).

## 1. Guideline compliance

| Course requirement | How we meet it | Where |
|---|---|---|
| Select 3–5 related papers | Five core papers | `research/literature_review.md` |
| Understand architectures and the maths | MobileNetV2 (depthwise-separable cost, inverted residual, linear bottleneck), EfficientNet (compound scaling, SE), consistency losses, our weighting | literature review sections 2, 3, 7 and section 4 below |
| Analyse strengths and weaknesses | Limitations per paper (stated vs ours) and a synthesis table | literature review |
| Re-implement and train the baseline methods | MobileNetV2 and EfficientNetB0 transfer learning (P1); fixed background-swap consistency (P4) | `feature/baseline-models`, `experiments/abcl/` |
| Propose and test our own improvement | Class-adaptive background consistency | `experiments/abcl/`; rows E5–E6 below |
| Compare before and after | Paired tests on identical test images plus the PlantDoc gap | `python -m evaluation compare / gap` |
| Organised, reproducible code | Manifests, seeds, predictions files with checkpoint hash and commit, unit tests | `evaluation/`, `experiments/` |
| Presentation | Papers, method, results | literature review, this protocol, `evaluation/` reports |
| Everyone can explain the project | Team walk-through of this file and the review | before the discussion |

## 2. Data

- **Internal (controlled):** PlantVillage, 23 classes, deduplicated, with the nested `Dataset/Dataset` copy ignored. Split **by leaf group** into train/val/test = 70/15/15, balanced per class, seed 42: `experiments/dataset/manifests/{train,val,test}.csv`. The split passes `python -m evaluation check-split`. Main internal results are reported on `test_original.csv` (3,887 images with no pre-augmented copies); the full test split is a secondary number.
- **External (real-world):** `experiments/dataset/manifests/plantdoc_eval.csv`, 1,644 PlantDoc images of the shared classes from both PlantDoc folders, one copy per duplicate set and with label conflicts removed. The 147-image subset from PlantDoc's own `test` folder is reported as well. Never used for training, model selection, λ tuning or weight estimation.
- **Background test set (controlled shift):** every internal test image composited onto K = 3 backgrounds drawn from a **held-out background pool** (never used in training). Each variant keeps `source_filepath` / `image_id` for pairing.
- **Background sources:** solid colour, Gaussian noise and blurred natural textures (the P5 recipe), with masks from PlantVillage's segmented release or a fixed segmentation method, and edge feathering. Training and test backgrounds come from disjoint pools.

## 3. Fixed training settings (all runs)

Input 224×224 with bilinear resizing, and model-specific preprocessing (MobileNetV2 `[-1, 1]`, EfficientNetB0 raw 0–255). ImageNet initialisation. Two-stage fine-tuning (frozen head, then top blocks unfrozen), AdamW, cosine schedule. The **same** epoch budget, augmentation and early stopping on **validation macro-F1** for every run. Seeds {0, 1, 2}: three runs per configuration, reported as mean ± sd. The exact values are set in the baseline configuration and reused unchanged for every later row.

## 4. Loss functions under test

Let x be an image, x′ = B(x) the same leaf on a new training background, p = softmax(f(x)), q = softmax(f(x′)), and y the label.

- **Standard:** `L = CE(p, y)`
- **Background replacement (augmentation only):** `L = CE(q, y)` with probability ρ, otherwise `CE(p, y)`
- **Consistency term:** `D(p, q) = JS(p ‖ q)`, the Jensen–Shannon divergence between softmax outputs (symmetric, bounded by ln 2), as implemented in `experiments/abcl/losses.py`. P4's own penalty, the squared L2 distance `‖p − q‖₂²` (P4 Eq. 4), is run as ablation A6.
- **Fixed consistency (P4 form):** `L = CE(p, y) + CE(q, y) + λ · D(p, q)` with λ = 1, P4's untuned default. λ* tuned on validation is reported as well.
- **Class-adaptive consistency (ours):** `L = CE(p, y) + CE(q, y) + λ · w_y · D(p, q)`, with the same λ and the same D as fixed consistency, so the **only** difference is w_y.

**Background-sensitivity score and weights (ours):**
1. Train the *standard* model (E0) and freeze it.
2. On a **calibration subset of the training split** (for example 20% of train groups, with the calibration background pool), compute `s_c = mean_{i∈c} JS(p_i ‖ q_i) / ln 2` (BSS, in [0, 1]).
3. `w_c = clip((s_c / s̄)^γ, w_min, w_max)` with γ = 1, w_min = 0.25 and w_max = 4.
4. **Renormalise** so that `Σ_c π_c w_c = 1`, where π_c is the class frequency in train. ABCL then has the same *average* penalty as fixed consistency with the same λ, so any gain cannot come from a larger total penalty.
5. Freeze w and log it (`experiments/bss_weights_v1.json`). A dynamic variant (w re-estimated every N epochs) is optional, see A5.

Primary comparison at λ = 1 (P4's setting). Secondary: λ is tuned **once**, on validation, for the fixed-consistency run (grid {0.1, 0.3, 1.0, 3.0}), and that λ* is reused for every consistency variant.

## 5. Run matrix (main experiments)

| ID | Backbone | Training | Purpose |
|---|---|---|---|
| E0a | MobileNetV2 | standard | baseline and P1 reproduction |
| E0b | EfficientNetB0 | standard | baseline and P1 reproduction |
| — | — | **select the backbone on validation macro-F1 (and ms/image)** | |
| E1 | selected | background replacement (augmentation) | does more diverse data alone help? |
| E2 | selected | generic augmentation consistency (colour and geometric view, no background change) | P4 control: is it just "any consistency"? |
| E3 | selected | fixed background consistency (λ*) | P4 reproduction, the strongest baseline |
| E4 | selected | frequency-weighted consistency, w_c ∝ π_c^(−1/2), normalised | SCL-style control: is it just imbalance? |
| E5 | selected | **class-adaptive background consistency (ours)** | main contribution |
| E6 (optional) | other backbone | E0 and E5 | does the effect transfer across backbones? |

3 seeds × (E0a, E0b, E1–E5) = 21 training runs, plus up to 6 for E6.

## 6. Ablation study (on E5)

| ID | Change from E5 | Question |
|---|---|---|
| A1 | random permutation of w across classes (same values) | does the *assignment* of weights matter, or only their spread? |
| A2 | inverted weights w_c ∝ 1/s_c | sanity check: should be no better than E3 |
| A3 | γ ∈ {0.5, 2} | sensitivity to how sharp the weighting is |
| A4 | no renormalisation | how much of any gain is just a larger total penalty |
| A5 | dynamic w (re-estimated every 5 epochs) | static vs online sensitivity |
| A6 | D = squared L2 on softmax (exact P4 Eq. 4) instead of JS, for both E3 and E5 | robustness to the choice of D; exact P4 reproduction |
| A7 | consistency on penultimate features (cosine) instead of logits | output- vs feature-level invariance |

A1 and A4 are the most important for the presentation, because they separate "adaptive" from "just more or differently distributed regularisation".

## 7. Metrics and statistics

For each run, on the internal **test** split, the background test set and PlantDoc:
- Accuracy, macro precision, macro recall, **macro F1 (primary)**, balanced accuracy, per-class P/R/F1, confusion matrix, top confusions, NLL/ECE, ms/image on CPU.
- Background: flip rate, mean JS, per-class BSS, accuracy drop, and the share of "broken by background" images (`evaluation consistency`).
- Domain gap on the 18 shared classes, `full` and `restricted` protocols, with and without the healthy mappings (`evaluation gap`).
- Uncertainty: 95% bootstrap CIs resampled by `group_id` (1,000 draws). For paired comparisons against E3 (and E0): McNemar exact test and paired bootstrap Δ macro-F1. Seeds: mean ± sd over the 3 runs. Holm correction across the E1–E5 comparisons.

## 8. Decision rules (written before seeing results)

ABCL is called an improvement **only if**, compared with E3 (fixed consistency) at the same λ:
1. PlantDoc macro-F1 (18 classes, full protocol) is higher on the mean of 3 seeds **and** the paired-bootstrap 95% CI of Δ excludes 0 on at least 2 of the 3 seeds, **or** the background flip rate is lower with the same criterion; and
2. internal test macro-F1 drops by no more than 1 point; and
3. A1 (permuted weights) does worse than E5, which shows the gain comes from the sensitivity-based assignment.

Anything else is reported as "no significant improvement", together with the measured numbers. A negative result is a valid outcome. All runs, including failed ones, go into `experiments/run_registry.csv`.

## 9. Change log

- 2026-12-19: first version.
- 2026-12-24: superseded for the final experiments by `final_training_protocol.md`; see `methodology.md`.
- 2026-12-20: loss written as CE + CE + λD with λ = 1 (P4 Eq. 4); D = JS as in `experiments/abcl/losses.py`, with P4's squared L2 as ablation A6; data section points to the final split manifests.
