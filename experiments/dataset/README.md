# Dataset (branch `feature/dataset`)

> **Frozen on 2026-12-20 at commit `24f9065`.** The splits and the 23-class mapping must not change without agreement of the whole team (see [Frozen split](#frozen-split)). `experiments/abcl` pins this commit.

## Where everything is

| Need | File |
|---|---|
| Train / val / test lists | `manifests/train.csv`, `val.csv`, `test.csv` |
| **Main evaluation** (no pre-augmented copies) | `manifests/val_original.csv` (model selection), `manifests/test_original.csv` (results) |
| **External evaluation** (PlantDoc) | `manifests/plantdoc_eval.csv`. Report 18 classes: drop spider mites |
| 23 classes in output order + PlantDoc mapping | `class_mapping.json` |
| PlantDoc mapping review, excluded classes and reasons | [`PLANTDOC_MAPPING.md`](PLANTDOC_MAPPING.md) |
| Statistics (totals, per split, per class, distribution, exclusions) | [`DATASET_STATISTICS.md`](DATASET_STATISTICS.md), `statistics/*.csv`, `statistics/class_distribution.png` |
| Leakage report | [`LEAKAGE_REPORT.md`](LEAKAGE_REPORT.md) |
| Source, preprocessing, augmentation, split method | [`DATA_CARD.md`](DATA_CARD.md) |
| Pipeline details and first audit | [`DATASET_REPORT.md`](DATASET_REPORT.md) (generated) |
| Freeze fingerprints | `SPLITS_LOCK.json` |

## Run it (Mazen, everyone)

Same commands on Windows, Linux, macOS and Colab. Run them from the repository root.

```bash
git clone https://github.com/tryingg201/ARDY.git && cd ARDY
git checkout feature/dataset            # after the PR is merged: deep-learning

python -m venv .venv                    # optional; Windows: .venv\Scripts\activate, else: source .venv/bin/activate
pip install -r experiments/dataset/requirements.txt

# 1. Check that your copy of the frozen split is intact (seconds, no download)
python experiments/dataset/verify_dataset.py

# 2. External data: PlantDoc at the pinned commit -> data/external/PlantDoc-Dataset (git-ignored, ~1 GB)
python experiments/dataset/fetch_plantdoc.py

# 3. Rebuild the split from the images and confirm it is byte-identical (~1-2 min)
python experiments/dataset/prepare_dataset.py --plantdoc-dir data/external/PlantDoc-Dataset
git status --short experiments/dataset   # must print nothing
python experiments/dataset/verify_dataset.py --plantdoc-dir data/external/PlantDoc-Dataset --hash   # ALL CHECKS PASSED

# 4. Optional
python experiments/dataset/make_statistics.py   # statistics from the manifests: same tables everywhere; the PNG chart can differ byte-wise between machines (fonts)
python experiments/dataset/leakage_audit.py --plantdoc-dir data/external/PlantDoc-Dataset   # ~10 min, needs OpenCV
python experiments/dataset/find_same_leaf.py --plantdoc-dir data/external/PlantDoc-Dataset  # ~6 min, needs OpenCV; only to rebuild the link files
```

If step 3 shows changes, stop and tell the team: do not commit them.

Tested to give byte-identical output from a clean checkout with Python 3.11 / numpy 1.26 / Pillow 10.4, Python 3.11 / numpy 2.0 / Pillow 10.4, Python 3.12 / numpy 2.2 / Pillow 11.3 (Colab-like) and Python 3.13 / numpy 2.5 / Pillow 13.0 (the ABCL pins). `prepare_dataset.py` needs only numpy and Pillow. `same_leaf_links.csv` and `plantdoc_duplicate_links.csv` are committed, so OpenCV is not needed to reproduce the split.

Windows notes: `.gitattributes` keeps the CSV/JSON files LF so the SHA-256 values match. The longest path is 157 characters, and no two files differ only by case.

Loading:

```python
import json, pandas as pd
D = "experiments/dataset/"
classes = json.load(open(D + "class_mapping.json"))["classes"]          # index = model output
train = pd.read_csv(D + "manifests/train.csv")                          # path relative to plant_doctor/Dataset/
test = pd.read_csv(D + "manifests/test_original.csv")
x_train = ("plant_doctor/Dataset/" + train["path"]).tolist(); y_train = train["class_idx"].tolist()

ext = pd.read_csv(D + "manifests/plantdoc_eval.csv")                    # path relative to the PlantDoc clone
ext = ext[ext["mapped_class"] != "Tomato_Spider_mites_Two_spotted_spider_mite"]   # 18-class protocol, 1,642 images
x_ext = ("data/external/PlantDoc-Dataset/" + ext["path"]).tolist(); y_ext = ext["mapped_class_idx"].tolist()
```

## Rules for using the data

- **Augmentation only on training data.** val / test / PlantDoc get resize + normalisation only (DATA_CARD §3).
- **PlantDoc only for external evaluation** in the agreed experiments: never for training, early stopping, hyperparameter or λ tuning, or BSS weights.
- **Model selection on `val_original`**, final numbers on `test_original`; the full `val` / `test` is a secondary number.
- **Macro-F1 is the primary metric** (class imbalance 21.4×); bootstrap by `group_id`.

## Frozen split

`SPLITS_LOCK.json` stores the SHA-256 of `class_mapping.json` and the nine manifest files. `verify_dataset.py` fails if any of them changes. `train.csv` has SHA-256 `13544f08…`, the value recorded in `experiments/abcl/evidence/cache_metadata.json`.

To change the split or the mapping:
1. Open an issue/PR that explains the problem with evidence.
2. Get agreement from the whole team, because the ABCL cache and every trained checkpoint depend on these files.
3. Make the change on a branch, run `verify_dataset.py --write-lock`, record the reason in this README, and re-run every affected experiment.

Additive files (a new optional subset, for example) do not change the frozen files and need no re-freeze.

## Pipeline

| Script | Does | Writes |
|---|---|---|
| `prepare_dataset.py` | scan, exclude, leaf groups, split, manifests, report | `manifests/`, `class_mapping.json`, `stats.json`, `DATASET_REPORT.md` |
| `find_same_leaf.py` | ORB + RANSAC same-leaf links (PlantVillage) and same-photo links (PlantDoc) | `same_leaf_links.csv`, `plantdoc_duplicate_links.csv` |
| `verify_dataset.py` | 33+ consistency checks, including the freeze fingerprints | nothing (`--write-lock` only on an agreed change) |
| `leakage_audit.py` | independent leakage audit | `leakage_audit.json`, `manifests/leakage_audit_flagged.csv` |
| `make_statistics.py` | statistics tables and chart | `DATASET_STATISTICS.md`, `statistics/` |
| `fetch_plantdoc.py` | download PlantDoc at commit `5467f60` | `data/external/PlantDoc-Dataset/` |

Manual decisions are kept as data: `near_duplicate_review.csv` (same-leaf decisions used by the split) and `leakage_audit_review.csv` (verdicts on audit flags).

Nothing under `plant_doctor/` or the PlantDoc clone is ever modified or deleted. The nested `plant_doctor/Dataset/Dataset/` duplicate can be removed in a separate PR; the pipeline ignores it.
