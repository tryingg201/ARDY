# Dataset preparation (branch `feature/dataset`)

All numbers: [`DATASET_REPORT.md`](DATASET_REPORT.md). Nothing under `plant_doctor/` or the PlantDoc clone is modified or deleted.

## Reproduce

```bash
pip install -r experiments/dataset/requirements.txt
python experiments/dataset/fetch_plantdoc.py                 # PlantDoc @ 5467f60 -> data/external/PlantDoc-Dataset (git-ignored, ~1 GB)

# optional, ~6 min on 2 CPU cores: recompute the committed link files
python experiments/dataset/find_same_leaf.py --plantdoc-dir data/external/PlantDoc-Dataset

python experiments/dataset/prepare_dataset.py --plantdoc-dir data/external/PlantDoc-Dataset   # ~1 min
python experiments/dataset/verify_dataset.py  --plantdoc-dir data/external/PlantDoc-Dataset   # must print ALL CHECKS PASSED
```

`same_leaf_links.csv` and `plantdoc_duplicate_links.csv` are committed, so `prepare_dataset.py` reproduces the split byte-for-byte without OpenCV. Re-running `find_same_leaf.py` with another OpenCV version can change a few link scores; commit the new files if you do.

On Colab, clone the repo, `cd` into it and run the same commands (`--dest /content/PlantDoc-Dataset` is fine too).

PlantDoc: `https://github.com/pratikkayal/PlantDoc-Dataset`, CC BY 4.0.

## What was found

- `plant_doctor/Dataset/Dataset/` is a byte-identical copy of `plant_doctor/Dataset/<class>/` (34,977 files each). Only the top-level copy is used. Deleting the nested copy should be a separate, reviewed PR.
- 1 non-image file (`svn-r6Yb5c`) and 22 exact duplicates (same md5, never across classes) are excluded: `manifests/removed_files.csv`.
- The data is PlantVillage with **pre-augmented copies** (`_flipLR`, `_flipTB`, `_90deg`, `_180deg`, `_270deg`, `_new30degFlipLR/TB`, `_newGRR`, `_newPixel25`): 8,926 of 34,954 usable images.
- **Several photos of the same leaf** under different names: `... copy` / `... copy 2` (crops of one photo, Corn), `Leaf 388.1` (re-shot, Tomato), and consecutive camera numbers (`JR_HL 8690` / `JR_HL 8692`). The first split put 415 such source photos (1,543 images) in two splits; now 0.
- **PlantDoc** has 84 sets of copies of one photo (12 byte-identical). In 35 sets the copies carry different labels (e.g. the same photo as `Potato leaf late blight` and `Tomato leaf late blight`); those 72 images are excluded, and only one copy of the other sets is evaluated.

## How the split avoids leakage

1. Each image gets a *source photo* name: class + file name without UUID, augmentation suffix, `copy N` and `.N` re-shot suffix.
2. Source photos are merged into *leaf groups* when they share an md5 or an identical dHash, when ORB + RANSAC finds >= 10 inliers (`same_leaf_links.csv`, from `find_same_leaf.py`), or when a person marked them as the same leaf (`near_duplicate_review.csv`). A manual `different_leaf` decision vetoes the automatic link for that pair.
3. Whole leaf groups go to train / val / test (70 / 15 / 15, seed 42), balanced per class by image count.
4. Checks after splitting: no leaf group, md5, source photo or ORB link in two splits; every remaining cross-split dHash pair (Hamming <= 4) was reviewed by eye as different leaves (`manifests/cross_split_near_duplicates.csv`).

Known limit: re-shots whose photo numbers are far apart *and* look different to dHash are not searched; see report section 6.

## Files

| File | Use |
|---|---|
| `manifests/{train,val,test}.csv` | `path` (relative to `plant_doctor/Dataset/`), `class`, `class_idx`, `group_id`, `split`, `is_augmented`, `md5`, size, `source_key` |
| `manifests/{val,test}_original.csv` | val / test without pre-augmented copies: **report main results on these** |
| `manifests/all.csv` | the three splits together |
| `manifests/plantdoc_eval.csv` | **external test set**: shared classes, one copy per duplicate set, label conflicts removed |
| `manifests/plantdoc.csv` | every PlantDoc image with folder, mapped class, `mapping_confidence`, `dup_group`, `eval_status`, `use_for_eval` |
| `manifests/cross_split_near_duplicates.csv` | remaining cross-split dHash pairs and their review decision |
| `manifests/removed_files.csv` | corrupt and exact-duplicate files left out |
| `class_mapping.json` | the 23 class names in `class_idx` order (same order as the legacy `treatments.json`) + PlantDoc mapping |
| `near_duplicate_review.csv` | manual same-leaf / different-leaf decisions |
| `same_leaf_links.csv`, `plantdoc_duplicate_links.csv` | output of `find_same_leaf.py` (ORB inliers, dHash distance) |
| `stats.json` | raw numbers behind the report |

Loading (framework-independent):

```python
import pandas as pd
root = "plant_doctor/Dataset/"
train = pd.read_csv("experiments/dataset/manifests/train.csv")
test = pd.read_csv("experiments/dataset/manifests/test_original.csv")
paths, labels = (root + train["path"]).tolist(), train["class_idx"].tolist()

pd_root = "data/external/PlantDoc-Dataset/"
ext = pd.read_csv("experiments/dataset/manifests/plantdoc_eval.csv")
ext_paths, ext_labels = (pd_root + ext["path"]).tolist(), ext["mapped_class_idx"].tolist()
```

## Decisions the team still has to confirm

1. **PlantDoc size.** Our models never train on PlantDoc, so I suggest `plantdoc_eval.csv` (1,644 images from both PlantDoc folders) as the external set, and also reporting the 147-image PlantDoc `test` folder subset.
2. **PlantDoc label noise.** The 5 name-only mappings are correct, but those folders contain stock photos (apple fruit, drawings, a black-pepper plant). Kept as-is; report it as a limitation.
3. **Main metrics on `val_original` / `test_original`** (3,887 images each). The full `val` / `test` with augmented copies can be reported as a secondary number.
4. **Imbalance 21.4x** (Potato healthy 150 vs Tomato yellow-leaf-curl 3,206). Report macro-F1, not only accuracy; Mazen decides on class weights.
5. **Not evaluable on PlantDoc:** Apple black rot, Corn healthy, Potato healthy, Tomato target spot. Spider mites has only 2 PlantDoc images.
6. PlantVillage is lab-background; PlantDoc is in-the-wild. Expect a large external drop, and treat it as a result, not a bug.
