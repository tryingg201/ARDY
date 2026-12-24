## Dataset: leak-free splits, original-only eval sets, PlantDoc external set

**Base:** `deep-learning` ← **Head:** `feature/dataset` (2 commits)

### Summary
- Audit, de-duplication and group-aware 70/15/15 split of the 23-class PlantVillage data (34,954 usable images), reproducible from one script with seed 42.
- Images of the same leaf are now kept in one split. The first split leaked: 415 source photos (1,543 images) were in two splits because of `copy N` / `Leaf N.M` file names, and re-shots under other camera numbers were not grouped. After the fix there are 0 cross-split groups, md5s, source photos and ORB same-leaf links.
- Main results go on `val_original.csv` / `test_original.csv` (3,887 images each, no pre-augmented copies).
- External test set `plantdoc_eval.csv`: 1,644 PlantDoc images in 19 shared classes. It keeps one copy per duplicate set and drops 72 images whose copies carry conflicting labels.

### What changed in this round
1. **27 near-duplicate pairs reviewed by eye:** 21 were the same leaf, 6 different (`near_duplicate_review.csv`).
2. **Name variants grouped:** `... copy`, `... copy 2` (crops of one photo) and `Leaf 388.1` (re-shot of one leaf).
3. **Re-shots under other photo numbers** linked with ORB + RANSAC (`find_same_leaf.py` → `same_leaf_links.csv`). Links with ≥ 10 inliers are applied; the threshold was calibrated visually.
4. **Original-only manifests:** `val_original.csv`, `test_original.csv`.
5. **5 "probable" PlantDoc mappings** checked on 18 random images each. All five are correct; the label noise is documented in report section 5.
6. **Duplicates inside PlantDoc:** 84 sets (12 byte-identical); 35 sets have conflicting labels.
7. **Data download and environment:** `fetch_plantdoc.py` (pinned commit `5467f60`) and `requirements.txt`.
8. **`verify_dataset.py`:** 33 checks, all passing (paths exist, md5 match, splits disjoint, class order, PlantDoc eval set clean).

### How to check
```bash
pip install -r experiments/dataset/requirements.txt
python experiments/dataset/fetch_plantdoc.py
python experiments/dataset/prepare_dataset.py --plantdoc-dir data/external/PlantDoc-Dataset
git status   # no changes = byte-for-byte reproducible
python experiments/dataset/verify_dataset.py --plantdoc-dir data/external/PlantDoc-Dataset --hash
```

### Changes for other branches
- The split is new. Any manifest copied from the first version is out of date.
- Manifests gained a `source_key` column. `plantdoc.csv` gained `dup_group`, `dup_set_size`, `eval_status` and `use_for_eval`.
- `near_duplicate_examples.json` was replaced by `manifests/cross_split_near_duplicates.csv`.

### Known limits
- Re-shots of one leaf whose photo numbers are far apart *and* whose dHash differs by more than 12 are not searched, so a small residual overlap is possible. A CNN-embedding nearest-neighbour search on GPU would close it.
- The largest leaf group has 47 images (2–3 near-identical Apple black-rot leaves joined by a chain of links). This over-merge is harmless.
- `plant_doctor/` is untouched. The nested `Dataset/Dataset/` copy should be removed in a separate PR.

### Decisions for the team
See README "Decisions the team still has to confirm" (external-set size, PlantDoc noise, primary metrics, class weights).
