# PlantDoc ↔ PlantVillage class mapping

Source of truth: `class_mapping.json` → `plantdoc_to_plantvillage` (frozen, see `SPLITS_LOCK.json`). PlantDoc: `pratikkayal/PlantDoc-Dataset` at commit `5467f60`, 2,578 images in 28 folders, CC BY 4.0.

**Use:** PlantDoc is used only for external evaluation in the agreed experiments: never for training, model selection, early stopping, λ tuning or BSS weight estimation.

## How each mapping was checked

A mapping is accepted only if **plant species and disease are the same**:
1. **Name:** PlantDoc folder name matches the PlantVillage class (plant + disease, or plant + "leaf" = healthy).
2. **Images:** a random sample of each folder (seed 5) was checked by eye. The 5 name-only mappings got 18 images each on 2026-12-19; the other 14 got 12 images each on 2026-12-20. The question was "do these images show this plant with this disease?"

Label noise inside a folder (a few images of fruit, whole plants, stock photos with watermarks, or a lesion that looks like a neighbouring disease) does not change the mapping. It is a property of PlantDoc, which was scraped from the web, and it affects every model equally.

## The 19 mapped classes

| # | PlantDoc folder | Our class (index) | Plant | Disease | Name match | Visual check | PlantDoc images | In `plantdoc_eval.csv` |
|---:|---|---|---|---|---|---|---:|---:|
| 1 | Apple Scab Leaf | Apple___Apple_scab (0) | Apple | Apple scab (*Venturia inaequalis*) | exact | ✓ olive/dark scab lesions; a few fruit and stock photos | 93 | 92 |
| 2 | Apple rust leaf | Apple___Cedar_apple_rust (2) | Apple | Cedar apple rust | exact | ✓ orange-yellow rust spots | 89 | 89 |
| 3 | Apple leaf | Apple___healthy (3) | Apple | healthy | generic "leaf" = healthy | ✓ healthy foliage; about a third of the sample shows mainly apple fruit | 91 | 89 |
| 4 | Corn Gray leaf spot | Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot (4) | Maize | Gray leaf spot (*Cercospora zeae-maydis*) | exact | ✓ rectangular vein-bound lesions; a couple of NLB-like lesions | 68 | 63 |
| 5 | Corn rust leaf | Corn_(maize)___Common_rust_ (5) | Maize | Common rust (*Puccinia sorghi*) | exact | ✓ brown pustules | 116 | 115 |
| 6 | Corn leaf blight | Corn_(maize)___Northern_Leaf_Blight (6) | Maize | Northern leaf blight (*Exserohilum turcicum*) | "leaf blight" = NLB | ✓ long cigar-shaped lesions; a few rust or GLS-like images | 192 | 181 |
| 7 | Bell_pepper leaf spot | Pepper__bell___Bacterial_spot (8) | Bell pepper | Bacterial spot (*Xanthomonas*) | "leaf spot" = bacterial spot | ✓ water-soaked/necrotic spots; one Xanthomonas slide | 71 | 67 |
| 8 | Bell_pepper leaf | Pepper__bell___healthy (9) | Bell pepper | healthy | generic "leaf" = healthy | ✓ mostly healthy plants; one black-pepper (*Piper*) stock photo, some yellowing | 61 | 61 |
| 9 | Potato leaf early blight | Potato___Early_blight (10) | Potato | Early blight (*Alternaria solani*) | exact | ✓ concentric-ring lesions | 117 | 98 |
| 10 | Potato leaf late blight | Potato___Late_blight (11) | Potato | Late blight (*Phytophthora infestans*) | exact | ✓ large dark water-soaked lesions | 105 | 92 |
| 11 | Tomato leaf bacterial spot | Tomato_Bacterial_spot (13) | Tomato | Bacterial spot | exact | ✓ small dark spots (one field-overview photo) | 110 | 105 |
| 12 | Tomato Early blight leaf | Tomato_Early_blight (14) | Tomato | Early blight | exact | ✓ target-like lesions with yellow halo | 88 | 74 |
| 13 | Tomato leaf late blight | Tomato_Late_blight (15) | Tomato | Late blight | exact | ✓ greasy grey-brown blotches | 111 | 100 |
| 14 | Tomato mold leaf | Tomato_Leaf_Mold (16) | Tomato | Leaf mold (*Passalora fulva*) | "mold" = leaf mold | ✓ pale-yellow patches, olive underside | 91 | 90 |
| 15 | Tomato Septoria leaf spot | Tomato_Septoria_leaf_spot (17) | Tomato | Septoria leaf spot | exact | ✓ many small grey-centred spots | 151 | 138 |
| 16 | Tomato two spotted spider mites leaf | Tomato_Spider_mites_Two_spotted_spider_mite (18) | Tomato | Two-spotted spider mite | exact | ✗ **not usable**: both images are comparison panels of 4 problems (bacterial spot, bacterial speck, early blight, mite damage) | 2 | 2 |
| 17 | Tomato leaf yellow virus | Tomato__Tomato_YellowLeaf__Curl_Virus (20) | Tomato | Tomato yellow leaf curl virus | "yellow virus" = TYLCV | ✓ yellowing, curled, stunted leaflets | 76 | 72 |
| 18 | Tomato leaf mosaic virus | Tomato__Tomato_mosaic_virus (21) | Tomato | Tomato mosaic virus | exact | ✓ light/dark green mottling, distortion | 54 | 53 |
| 19 | Tomato leaf | Tomato_healthy (22) | Tomato | healthy | generic "leaf" = healthy | ✓ healthy foliage; some drawings and whole-plant scenes | 63 | 63 |
| | | | | | | | **1,749** | **1,644** |

**Verdict:** all 19 mappings match in plant and disease. **Report external results on 18 classes.** Spider mites stays in the mapping because it is semantically correct, but its 2 PlantDoc images cannot measure anything. This matches `research/data_and_model_audit.md` (18 shared classes). In code: drop `mapped_class == "Tomato_Spider_mites_Two_spotted_spider_mite"` from `plantdoc_eval.csv` → 1,642 images. The file itself is frozen and is not edited, because `feature/abcl` pins it.

Also report the three generic "leaf" → healthy mappings (rows 3, 8, 19) separately, with and without them, because they hold the most stock-photo noise.

## Excluded from PlantDoc and why

### Whole classes (829 images)

| PlantDoc folder | Images | Why excluded |
|---|---:|---|
| Squash Powdery mildew leaf | 130 | Squash is not one of our 5 plants |
| Raspberry leaf | 119 | Raspberry not in our dataset |
| Blueberry leaf | 117 | Blueberry not in our dataset |
| Peach leaf | 112 | Peach not in our dataset |
| Strawberry leaf | 96 | Strawberry not in our dataset |
| grape leaf | 69 | Grape not in our 23 classes (PlantVillage has grape, our Plant Doctor subset does not) |
| Soyabean leaf | 65 | Soybean not in our dataset |
| grape leaf black rot | 64 | Grape black rot ≠ Apple black rot: different plant |
| Cherry leaf | 57 | Cherry not in our 23 classes |

The model has no output for these plants, so any prediction would be wrong by construction.

### Images inside the 19 mapped classes (105 images)

| Reason | Images | Rule |
|---|---:|---|
| Same photo under two or more different labels | 72 | A duplicate set (md5, or dHash ≤ 10 with ≥ 20 ORB inliers) whose copies sit in different folders. The true label is unknown, so all copies are dropped. 35 sets, for example Potato late blight vs Tomato late blight, Corn gray leaf spot vs Corn leaf blight |
| Second copy of the same photo, same label | 33 | One copy is kept (PlantDoc `test` folder first, then path order), so no photo counts twice |

Every file with its reason: `statistics/exclusions.csv`. The links behind the duplicate sets: `plantdoc_duplicate_links.csv`.

### Our classes with no PlantDoc counterpart

Apple___Black_rot, Corn_(maize)___healthy, Potato___healthy and Tomato__Target_Spot have no PlantDoc folder, so they are evaluated only on the internal test set. Together with spider mites, external results cover 18 of our 23 classes.

## Checks run on the mapped images

- No PlantDoc evaluation image is identical to a PlantVillage image (md5, or dHash under all 8 rotations/flips); see `LEAKAGE_REPORT.md`.
- `verify_dataset.py` checks that `mapped_class_idx` follows the frozen class order, that each duplicate set appears once, and that no evaluated image has a copy under another label.
