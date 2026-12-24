# Data card: Plant Doctor crop-disease dataset

Covers what the data is, where it comes from, what is done to it, and how it is split. Numbers: `DATASET_STATISTICS.md`. Leakage: `LEAKAGE_REPORT.md`. External set: `PLANTDOC_MAPPING.md`.

## 1. Sources

| | Internal (train / val / test) | External (evaluation only) |
|---|---|---|
| Dataset | PlantVillage subset used by Plant Doctor (ARDY) | PlantDoc |
| Reference | Hughes & Salathé, *An open access repository of images on plant health*, arXiv:1511.08060 (2015) | Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection*, CoDS-COMAD 2020 |
| Location | `plant_doctor/Dataset/<class>/` in this repo (git) | `github.com/pratikkayal/PlantDoc-Dataset` @ `5467f60`, downloaded by `fetch_plantdoc.py` |
| Content | 23 classes, 5 plants (apple, maize, bell pepper, potato, tomato); single leaves photographed on a plain lab background | 28 folders, 13 plants; web images in field and garden settings, often several leaves, stock photos |
| Format | 256 × 256 JPEG (34,952 `.jpg`, 1 `.jpeg`, 1 `.png`) | mixed sizes, JPEG / PNG |
| Used images | 34,954 | 1,644 (19 shared classes; report 18, see mapping) |
| Licence | PlantVillage terms (research use) | CC BY 4.0 |

Pre-augmented copies: the 4 Apple and 4 Corn classes contain offline-augmented copies of the original photos, marked in the file name (`_flipLR` 1,872, `_90deg` 1,476, `_new30degFlipLR` 1,463, `_270deg` 1,453, `_flipTB` 1,253, `_180deg` 762, `_new30degFlipTB` 225, `_newGRR` 215, `_newPixel25` 207; total 8,926). This matches the "augmented PlantVillage" redistribution (team audit A2). Pepper, Potato and Tomato have none.

## 2. Preprocessing done by the dataset pipeline

**None on the pixels.** `prepare_dataset.py` only reads files and writes lists (manifests). No image is resized, re-encoded, cropped, segmented, moved, renamed or deleted, and nothing under `plant_doctor/` or the PlantDoc clone is changed.

What the pipeline decides:
1. **Which folders:** only the 23 top-level class folders. The nested `plant_doctor/Dataset/Dataset/` is a byte-identical second copy and is never read.
2. **Which files:** opened with Pillow and fully decoded; 1 non-image file is excluded. Of 22 sets of byte-identical files, one copy is kept (first by path).
3. **Labels:** the folder name is the class. `class_idx` follows `class_mapping.json`, the alphabetical order of the 23 folders, identical to the legacy `plant_doctor/treatments.json`.
4. **Leaf groups and split:** see section 4.

Preprocessing at **training / inference** time belongs to the model code and is fixed in `research/experimental_protocol.md` §3: 224 × 224 bilinear resize, then MobileNetV2 `[-1, 1]` or EfficientNetB0 raw 0–255 scaling. Background replacement and segmentation for ABCL live in `experiments/abcl/`, not here.

## 3. Augmentation

| Data | Augmentation |
|---|---|
| `train.csv` | Online augmentation allowed, defined in the training config and identical across all runs (protocol §3). Contains 6,219 offline pre-augmented copies; they stay because they belong to training leaves. |
| `val.csv`, `test.csv` | **No online augmentation**: resize + normalisation only. |
| `val_original.csv`, `test_original.csv` | Same, and without pre-augmented copies (3,887 images each). **Model selection uses `val_original`, main results use `test_original`.** |
| `plantdoc_eval.csv` | No augmentation; resize + normalisation only. Never used for training, early stopping, λ tuning or BSS weights. |

A pre-augmented copy is always in the same split as its original, because both are in one leaf group. A flipped or rotated copy therefore cannot reach the test set while its original is in training (checked under all 8 rotations/flips in `LEAKAGE_REPORT.md`).

## 4. How the split is made

1. **Source photo:** class + file name without the UUID prefix, the augmentation suffix, `copy N` (crops of one photo) and `.N` in `Leaf N.M` (re-shots).
2. **Leaf group:** source photos are joined (union-find) when they have the same md5, the same dHash, ≥ 10 ORB+RANSAC inliers (`same_leaf_links.csv`), or a manual same-leaf decision (`near_duplicate_review.csv`). 34,954 images → 25,902 source photos → 21,464 leaf groups (largest: 47 images).
3. **Split:** per class, groups are shuffled with seed 42 and assigned to train / val / test to reach 70 / 15 / 15 of the class's *images*. Whole groups move together; all 23 classes are in every split.
4. **Freeze:** the result was frozen on 2026-12-20 at commit `24f9065` (`SPLITS_LOCK.json`), the commit that `experiments/abcl` pins.

Result: train 24,473 · val 5,245 · test 5,236 (70.0 / 15.0 / 15.0 %).

## 5. Known limitations

- **Lab vs field:** PlantVillage has uniform backgrounds and one leaf per image; PlantDoc is the opposite. In-domain accuracy overstates field performance (the motivation for ABCL).
- **Residual same-leaf overlap:** re-shots of one leaf with far-apart photo numbers *and* different dHash are not searched exhaustively. The sampled estimate is in `LEAKAGE_REPORT.md`.
- **Imbalance 21.4×:** Potato healthy (150) vs Tomato YLCV (3,206). Use macro-F1.
- **Few real leaves in some classes:** Cedar apple rust has 1,753 images but only 246 leaf groups (35 / 29 original images in val / test). Its per-class scores have wide confidence intervals; bootstrap by `group_id`.
- **PlantDoc noise:** stock photos, fruit-only images, mixed scenes; spider mites unusable (2 comparison panels).
- **No external counterpart** for Apple black rot, Corn healthy, Potato healthy and Tomato target spot.
