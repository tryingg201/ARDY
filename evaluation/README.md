# Evaluation pipeline

Works on PyTorch (torchvision EfficientNetB0 / MobileNetV2) and Keras checkpoints, and on any predictions file in the format below, so it does not depend on how a model was trained.

```
manifest (CSV) ──predict──▶ predictions (CSV + .meta.json) ──evaluate / compare / gap / consistency──▶ reports
```

## Install

```bash
pip install -r evaluation/requirements.txt   # TensorFlow is needed only for `predict`
python -m pytest tests -q                     # 13 unit tests (the PyTorch one is skipped if torch is missing), no checkpoint needed
```

## File formats

**Manifest:** `filepath,label[,split,group_id,domain,image_id,source_filepath]`. Paths are relative to `--root` or absolute. `group_id` is the source leaf; copies such as `_270deg` or `_flipLR` share it.

**Predictions:** `filepath,true_label,pred_label,<manifest extras>,prob::<class_1>,…,prob::<class_K>`, with the probability columns in the model's output order. The sidecar `<name>.meta.json` stores the class names, checkpoint path and SHA-256, preprocessing, image size, interpolation, Git commit, TensorFlow version and ms/image. A model trained elsewhere can be evaluated by writing this CSV directly.

## Commands

```bash
# 0. Manifests. Final runs use experiments/dataset/manifests/*.csv directly (path/class/mapped_class columns are read as they are)
python -m evaluation manifest --root plant_doctor/Dataset --skip-dir Dataset --merge-duplicates --out manifests/pv_all.csv
python -m evaluation manifest --root PlantDoc-Dataset/train --domain plantdoc --out manifests/pd_train.csv

# 1. Leakage audit of a split manifest (fails on leaf groups or identical files crossing splits)
python -m evaluation check-split --manifest experiments/dataset/manifests/all.csv --root plant_doctor/Dataset

# 2. Predictions (once per checkpoint and evaluation set). PyTorch checkpoints from
#    experiments/baselines and experiments/abcl (best_model.pt); preprocessing follows --arch
python -m evaluation predict --model runs/abcl/experiments/efficientnet_b0_adaptive_seed0_*/best_model.pt \
    --arch efficientnet_b0 --class-names experiments/dataset/class_mapping.json \
    --manifest experiments/dataset/manifests/test_original.csv --root plant_doctor/Dataset \
    --run-name E5_adaptive_s0 --out runs/E5_s0/pv_test.csv
python -m evaluation predict --model .../best_model.pt --arch efficientnet_b0 --class-names experiments/dataset/class_mapping.json \
    --manifest experiments/dataset/manifests/plantdoc_eval.csv --root data/external/PlantDoc-Dataset --out runs/E5_s0/plantdoc.csv
# Keras models (legacy crop_model.h5): --framework keras --preprocessing legacy_rescale

# 3. One model: metrics.json, per_class.csv, confusion matrix (csv and png), top_confusions.csv
python -m evaluation evaluate --pred runs/E0a_s0/pv_test.csv --out-dir reports/E0a_s0

# 4. Several models on the SAME images: comparison table, McNemar, paired bootstrap of Δ macro-F1
python -m evaluation compare --pred runs/E3_s0/pv_test.csv runs/E5_s0/pv_test.csv \
    --names fixed_consistency abcl --out-dir reports/compare_E3_E5_s0

# 5. Controlled vs real-world gap on the shared classes: 19 (primary), 18 (without the 2-image spider-mite class), 15 (diseases only)
python -m evaluation gap --internal runs/E0a_s0/pv_test.csv --external runs/E0a_s0/plantdoc.csv --out-dir reports/gap_E0a_s0

# 6. Background consistency (original vs background-replaced variants, paired by image_id/source_filepath)
python -m evaluation consistency --original runs/E5_s0/pv_test.csv --variant runs/E5_s0/pv_test_bg.csv \
    --out-dir reports/bg_E5_s0
```

Preprocessing. PyTorch: bilinear resize to 224×224, `ToTensor`, then ImageNet mean/std (`efficientnet_b0`) or x·2 − 1 (`mobilenet_v2`). This is identical to `experiments/baselines/data/dataset.py` and `experiments/abcl/paired_dataset.py` (checked: maximum tensor difference 0.0). Keras modes: `mobilenet_v2` (x/127.5 − 1), `efficientnet` (raw 0–255), `legacy_rescale` (x/255, legacy `crop_model.h5`), `none`.

## Metric definitions

- Macro P/R/F1: the unweighted mean over classes with support. Primary metric: macro F1.
- Confidence intervals: percentile bootstrap, resampling `group_id` when present.
- McNemar: exact binomial test on discordant pairs.
- Domain gap: `M(PV test | S) − M(PlantDoc | S)`, absolute and relative. Two protocols: `full` (argmax over all 23 outputs; a prediction outside S is wrong) and `restricted` (argmax over S only).
- Background: flip rate, mean Jensen–Shannon divergence, per-class BSS = mean JS / ln 2, accuracy drop.

The code documents the formulas in `metrics.py`, `domain.py` and `consistency.py`.
