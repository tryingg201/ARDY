# Data and legacy-model audit

Audited commit: `fbda3a72` on `deep-learning` (legacy Plant Doctor code, model and data). Commands are in `evaluation/README.md`.

## Findings

| # | Finding | Evidence | Impact | Resolution |
|---|---|---|---|---|
| A1 | `plant_doctor/Dataset/Dataset/` is a byte-identical copy of the 23 class folders | MD5 sets identical for all 23 classes. `flow_from_directory("plant_doctor/Dataset")` finds **24 classes and 69,952 images** (a class named `Dataset` holding a second copy of every image) | The legacy loader trains on a fake 24th class and on every image twice | The final manifests read only the top-level class folders. `evaluation manifest --skip-dir Dataset` does the same |
| A2 | **Offline-augmented copies** in the 8 Apple and Corn classes (Kaggle "augmented PlantVillage"): `_270deg`, `_flipLR`, `_new30degFlipLR`, … | 34,976 files but only **27,057 distinct source leaves**. Cedar apple rust: 1,753 files from 274 leaves (6.4 per leaf). Apple scab, Black rot and Corn Cercospora: about 3.2 per leaf. Tomato, Potato and Pepper: 1.0 | A random split puts copies of one leaf in train and test. A naive 70/15/15 random split leaks **2,616 leaf groups** | Split by leaf group (`experiments/dataset/`). Main results on `test_original.csv`, which has no augmented copies |
| A3 | Exact and near duplicates with different file names | 22 MD5 groups (44 files), 47 identical-dHash groups (97 files), none across labels. A split by file name alone still left 11 identical files in different splits | Small, but enough to put a test image in training | Identical and near-identical files merged into the same leaf group (`--merge-duplicates`, and ORB/dHash links in `experiments/dataset/`) |
| A4 | Strong class imbalance | Potato___healthy 150 vs Tomato YLCV 3,206 (21.4×). Cedar apple rust has only 274 real leaves | Accuracy hides weak classes | Macro F1 is the primary metric. Bootstrap CIs resample whole leaf groups |
| A5 | Legacy training validates on **augmented** images (one `ImageDataGenerator` with augmentation and `validation_split`) on a random, non-grouped split | `plant_doctor/train_image_model.py` | The legacy validation accuracy is not a valid estimate | Not quoted anywhere. All new numbers come from the grouped test split |
| A6 | Legacy preprocessing is `x/255` into a **frozen** ImageNet MobileNetV2, whose weights expect [−1, 1] | Same file; `api.py` also uses `/255` | The frozen features see out-of-range inputs, a likely cause of the weak legacy model | New checkpoints use `mobilenet_v2` (x/127.5 − 1) or `efficientnet` (raw 0–255) preprocessing, recorded in every predictions file |
| A7 | Interpolation differs: training uses `nearest` (`flow_from_directory` default), the API uses PIL bicubic | Code | Small train/serve skew | Bilinear everywhere (protocol section 3); recorded per run |
| A8 | Class order lives only in `treatments.json` (alphabetical) | 23 names, matching the 23 outputs of `crop_model.h5` | A wrong order silently corrupts every metric | Same order in `experiments/dataset/class_mapping.json`. The evaluator refuses a class-count mismatch |
| A9 | PlantDoc is small, noisy and contains copies | Official test folder: 147 usable images of shared classes. Spider mites: 2 images. 84 sets of copies of one photo, 35 of them with conflicting labels. Some generic folders contain stock photos | A tiny, noisy external set gives unstable numbers | External set = 1,644 images from both PlantDoc folders, one copy per set, label conflicts removed (`plantdoc_eval.csv`). Results reported with CIs, and with and without the 3 healthy mappings |

## Shared classes with PlantDoc

`evaluation/configs/plantdoc_class_mapping.json` maps the same **19** classes as `experiments/dataset/class_mapping.json` (checked by a unit test): 16 diseases, of which spider mites has only 2 PlantDoc images, plus 3 healthy classes mapped to PlantDoc's generic "<crop> leaf" folders. Results are reported for 19 classes, for 18 without spider mites, and for 15 diseases (see `methodology.md`, section 9). Not evaluable on PlantDoc: Apple Black rot, Corn healthy, Potato healthy and Tomato Target Spot, which have no counterpart.

## Verification of the final split

`experiments/dataset/manifests/all.csv` (34,954 images) passes `python -m evaluation check-split`: no leaf group and no identical file appear in two splits, and all 23 classes appear in every split. None of the filename-based leaf groups from finding A2 crosses the split either.

## Pipeline check with the legacy `crop_model.h5`

This run checks that the pipeline works end to end. These are **not results**: the PlantVillage sample (20 images per class) overlaps the legacy training data, and only 157 images of the official PlantDoc test folder were used.

| 18 shared classes (no spider-mite images in this folder), full protocol | PlantVillage sample | PlantDoc test folder |
|---|---|---|
| Accuracy | 0.889 | 0.248 |
| Macro F1 | 0.890 | 0.220 |

7.6% of PlantDoc images were predicted as a class outside the shared set. Replacing the background of 115 PlantVillage images changed 46% of the predictions (accuracy 0.91 → 0.53). The direction matches Mohanty et al. (99.35% in-domain vs 31.4% on images from other sources).
