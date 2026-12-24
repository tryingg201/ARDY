# Data-leakage report

Frozen split: commit `24f9065` (`SPLITS_LOCK.json`). Audit date: 2026-12-20. Re-run: `python experiments/dataset/leakage_audit.py --plantdoc-dir data/external/PlantDoc-Dataset` (~10 min, 2 CPU cores); raw output in `leakage_audit.json` and `manifests/leakage_audit_flagged.csv`, visual verdicts in `leakage_audit_review.csv`.

## Verdict

| Question | Answer |
|---|---|
| Is any file in two splits (same bytes)? | **No.** 0 of 34,954, md5 recomputed from the images |
| Is a rotated or mirrored copy of an image in another split? | **No.** 18 candidate pairs checked by eye: all different leaves, except 1 re-shot (below) |
| Is a source photo, leaf group or detected same-leaf link in two splits? | **No.** 0 violations for every rule the split was built with |
| Is a PlantDoc evaluation image a copy of a PlantVillage image? | **No.** 0 identical; 3 near pairs are different photos |
| Can the test set still contain a leaf that is in training? | **Yes, a few: ~3% of `test_original`** (sampled estimate 3.3 %, 95 % CI 1.9–5.5 %), as different photos of the same leaf taken a few frames apart |

The split stays frozen (no files changed). Section 4 explains why the residual does not change the ABCL comparison, and lists the two options for the team.

## 1. Rules the split was built with (all 0)

From `verify_dataset.py` (33 checks) and `stats.json → leakage`:

| Check | Violations |
|---|---:|
| Leaf group in more than one split | 0 |
| Identical file (md5) in more than one split | 0 |
| Same source photo (name without UUID / augmentation / `copy N` / `Leaf N.M`) in more than one split | 0 |
| ORB same-leaf link (≥ 10 inliers, `same_leaf_links.csv`) across splits | 0 |
| Manually confirmed same-leaf pair (`near_duplicate_review.csv`) across splits | 0 |
| dHash ≤ 4 pairs across splits not reviewed | 0 (2 remaining pairs, both reviewed: different leaves) |
| Pre-augmented copy in a different split from its original | 0 (same source photo, same group) |

## 2. Independent checks (`leakage_audit.py`)

These do not reuse the pipeline's bookkeeping.

| Check | Result |
|---|---|
| md5 recomputed from every image vs the manifest | 0 mismatches; 0 md5 in two splits; 0 duplicates inside a split |
| dHash under all **8 rotations/flips** (catches a rotated or mirrored copy saved under another name), Hamming ≤ 4, val–train, test–train, test–val | 0 pairs at distance 0–2; 2 at 3; 16 at 4. Reviewed by eye: 17 different leaves (similar Cedar-rust and maize leaves, maize close-ups); **1 same leaf**: `Tomato_Bacterial_spot … GCREC_Bact.Sp 3396` (val) / `… 3397` (train) |
| PlantDoc eval (1,644) vs all 34,954 PlantVillage images: md5 and rotation/flip-aware dHash ≤ 4 | 0 identical; 3 pairs at distance 3–4, all Corn rust web photos vs lab photos: different photos |

## 3. Residual same-leaf estimate

PlantVillage often photographs one leaf several times. The split joins re-shots by name, dHash, and ORB matching of photos whose numbers are ≤ 5 apart or whose dHash is ≤ 12. To measure what that misses:

- **Sample:** 400 random `test_original` images (seed 2026), each matched with ORB + RANSAC against **every** training photo of its class: 437,516 pairs.
- **Flagged:** 91 test images had at least one training photo with ≥ 10 inliers. Every one was reviewed by eye (best match per image):

| Verdict | Test images |
|---|---:|
| **Same leaf as a training photo** | **13** |
| Uncertain | 4 |
| Different leaf (texture-only maize close-ups, one blurry YLCV training photo that matches many leaves, similar shapes) | 74 |

- **Estimate:** 13 / 400 = **3.3 %** of `test_original` (95 % Wilson CI 1.9–5.5 %), about **126 of 3,887 images** (74–213). Counting the uncertain ones: 4.3 % (2.7–6.7 %).
- **Where:** Tomato bacterial spot (6 incl. the val pair above), Tomato YLCV (3), and one each in Pepper bacterial spot, Pepper healthy, Tomato Septoria, Apple scab and Apple black rot. Pre-augmented classes are not over-represented.
- **Why they were missed:** 10 of the 13 pairs are 6–18 frames apart (one is 253 apart), outside the "≤ 5 apart" candidate rule. The other 3 are 1–4 frames apart and were scored, but stayed just under 10 inliers in the direction first scored (ORB matching is not symmetric).

## 4. What this means for the experiments

1. **ABCL vs baselines (E0–E5, A1–A7) is unaffected in direction.** Every run trains on the same `train.csv` and is tested on the same `test_original.csv`, so the few re-shot leaves help all models equally, and the paired tests compare like with like.
2. **The ABCL decision rule rests on PlantDoc and the background test set** (protocol §8). PlantDoc has **no** overlap with PlantVillage (section 2), so the external numbers are clean.
3. **Absolute in-domain scores are slightly optimistic**, because ~3 % of test leaves were seen as another photo. Write "in-domain accuracy may be slightly optimistic due to residual same-leaf re-shots (~3 %, estimated)" in the limitations.
4. **Validation** has the same kind of residual (the dHash check found one val/train re-shot). Early stopping and model selection may be marginally optimistic, equally for every run.

**Options for the team (not done, because the split is frozen and `feature/abcl` pins it):**

- **A. Keep everything, report the estimate** (above). No work, no risk to ABCL. *Recommended, at least until the final runs.*
- **B. Add a stricter test subset** `test_original_strict.csv`: a full scan of all 3,887 test images (≈ 75 min CPU) with the wider rule, plus a visual review of the hits, then remove the test images that share a leaf with training. **`train.csv` does not change**, so the ABCL cache hash stays valid. Report the main numbers on `test_original` and a sensitivity row on `strict`.

Re-splitting (moving these leaves into one split) would change `train.csv` and invalidate the ABCL cache. Not recommended at this stage.
