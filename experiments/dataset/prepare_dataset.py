#!/usr/bin/env python3
"""Dataset audit, de-duplication, group-aware splitting and PlantDoc mapping.

Owner: Ali (feature/dataset).  Run from anywhere:

    python experiments/dataset/prepare_dataset.py \
        --plantdoc-dir /path/to/PlantDoc-Dataset      # optional

Outputs (all in experiments/dataset/):
    manifests/{all,train,val,test}.csv   PlantVillage-style data (this repo)
    manifests/plantdoc.csv               external test set + class mapping
    manifests/removed_files.csv          corrupt / exact-duplicate files excluded
    class_mapping.json                   23 shared class names + PlantDoc mapping
    stats.json, DATASET_REPORT.md        numbers used in the report

Nothing inside plant_doctor/ is modified or deleted.
"""
import argparse, collections, csv, hashlib, json, random, re, sys
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
IMG_EXT = {".jpg", ".jpeg", ".png"}

# Augmented copies that ship inside the dataset (same leaf, transformed).
AUG = re.compile(r"_(flipLR|flipTB|90deg|180deg|270deg|new30degFlipLR|new30degFlipTB|newGRR|newPixel25)$")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}___(.+)$", re.I)
# Variants of one photo that the original names do not mark as augmentation (checked visually):
#   "RS_NLB 3931 copy 2"        -> crops of the same field photo (Corn classes)
#   "GH_HL Leaf 388.1", "GHLB_PS Leaf 35.1 Day 13" -> re-shots of the same leaf (Tomato classes)
COPY_SUFFIX = re.compile(r"\s*copy(\s+\d+)?$", re.I)
LEAF_RESHOT = re.compile(r"(leaf\s*\d+)\.\d+", re.I)
JPG_IN_STEM = re.compile(r"\.?jpe?g$", re.I)  # one file is named "...Leaf 123.1JPG.JPG"

# Same-leaf links (find_same_leaf.py): union two leaf groups when ORB+RANSAC finds
# at least this many inliers. Calibrated by eye on random samples per inlier band.
MIN_INLIERS = 10

# PlantDoc folder -> (PlantVillage class, confidence).  Only classes that exist in both
# datasets are mapped. "verified" = was a name-only match, then checked on a random
# sample of 18 images per folder (see DATASET_REPORT.md section 5).
PLANTDOC_MAP = {
    "Apple Scab Leaf": ("Apple___Apple_scab", "exact"),
    "Apple rust leaf": ("Apple___Cedar_apple_rust", "exact"),
    "Apple leaf": ("Apple___healthy", "verified"),
    "Bell_pepper leaf spot": ("Pepper__bell___Bacterial_spot", "verified"),
    "Bell_pepper leaf": ("Pepper__bell___healthy", "verified"),
    "Corn Gray leaf spot": ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "exact"),
    "Corn leaf blight": ("Corn_(maize)___Northern_Leaf_Blight", "verified"),
    "Corn rust leaf": ("Corn_(maize)___Common_rust_", "exact"),
    "Potato leaf early blight": ("Potato___Early_blight", "exact"),
    "Potato leaf late blight": ("Potato___Late_blight", "exact"),
    "Tomato Early blight leaf": ("Tomato_Early_blight", "exact"),
    "Tomato Septoria leaf spot": ("Tomato_Septoria_leaf_spot", "exact"),
    "Tomato leaf bacterial spot": ("Tomato_Bacterial_spot", "exact"),
    "Tomato leaf late blight": ("Tomato_Late_blight", "exact"),
    "Tomato leaf mosaic virus": ("Tomato__Tomato_mosaic_virus", "exact"),
    "Tomato leaf yellow virus": ("Tomato__Tomato_YellowLeaf__Curl_Virus", "exact"),
    "Tomato leaf": ("Tomato_healthy", "verified"),
    "Tomato mold leaf": ("Tomato_Leaf_Mold", "exact"),
    "Tomato two spotted spider mites leaf": ("Tomato_Spider_mites_Two_spotted_spider_mite", "exact"),
}


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def dhash(img):
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def inspect(path):
    """Return dict(md5, ok, err, w, h, dhash) for one file."""
    out = {"md5": hashlib.md5(path.read_bytes()).hexdigest(), "ok": True, "err": "", "w": 0, "h": 0, "dhash": 0}
    if path.suffix.lower() not in IMG_EXT:
        out.update(ok=False, err="not an image file (extension '%s')" % path.suffix)
        return out
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.load()
            out.update(w=im.size[0], h=im.size[1], dhash=dhash(im))
    except Exception as e:  # corrupt / truncated
        out.update(ok=False, err=str(e)[:100])
    return out


def group_key(cls, name):
    """Return ("class|source photo name", is_augmented). Variants of one photo share the key."""
    stem = Path(name).stem
    is_aug = bool(AUG.search(stem))
    stem = AUG.sub("", stem)
    m = UUID.match(stem)
    src = (m.group(1) if m else stem).strip()
    src = JPG_IN_STEM.sub("", src)
    src = LEAF_RESHOT.sub(r"\1", src)
    src = COPY_SUFFIX.sub("", src).strip().lower()
    return f"{cls}|{src}", is_aug


def read_links(path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path and Path(path).is_file() else []


def scan_plantvillage(ds):
    classes = sorted(d.name for d in ds.iterdir() if d.is_dir() and d.name != "Dataset")
    recs = []
    for cls in classes:
        for f in sorted((ds / cls).iterdir()):
            if f.is_file():
                r = inspect(f)
                r.update(cls=cls, rel=f"{cls}/{f.name}", name=f.name)
                recs.append(r)
    return classes, recs


def verify_nested(ds, recs):
    nested = ds / "Dataset"
    if not nested.is_dir():
        return {"exists": False}
    top = {r["rel"]: r["md5"] for r in recs}
    n_files = n_same = n_missing = 0
    for f in sorted(nested.rglob("*")):
        if f.is_file():
            n_files += 1
            rel = f.relative_to(nested).as_posix()
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if top.get(rel) == h:
                n_same += 1
            else:
                n_missing += 1
    return {"exists": True, "files": n_files, "identical_to_top_level": n_same, "different_or_missing": n_missing}


def split_groups(groups_by_class, seed):
    """groups_by_class: {cls: {gid: [rec,...]}} -> {gid: split}.  File-count balanced per class."""
    rng = random.Random(seed)
    assign = {}
    for cls in sorted(groups_by_class):
        gids = sorted(groups_by_class[cls])
        rng.shuffle(gids)
        total = sum(len(groups_by_class[cls][g]) for g in gids)
        target = {s: total * r for s, r in RATIOS.items()}
        count = {s: 0 for s in RATIOS}
        for g in gids:
            s = max(RATIOS, key=lambda k: (target[k] - count[k], k == "train"))
            assign[g] = s
            count[s] += len(groups_by_class[cls][g])
    return assign


def near_dup_cross_split(recs, max_dist=4):
    """All image pairs (same class, different split) whose dHash Hamming distance <= max_dist."""
    by_cls = collections.defaultdict(list)
    for r in recs:
        by_cls[r["cls"]].append(r)
    pairs = []
    for cls, rs in by_cls.items():
        h = np.array([r["dhash"] for r in rs], dtype=np.uint64)
        sp = np.array([r["split"] for r in rs])
        for i in range(len(rs) - 1):
            d = popcount64(h[i] ^ h[i + 1:])
            for j in np.nonzero((d <= max_dist) & (sp[i + 1:] != sp[i]))[0]:
                pairs.append((rs[i], rs[i + 1 + j], int(d[j])))
    hits = {t: sum(p[2] <= t for p in pairs) for t in range(max_dist + 1)}
    return hits, pairs


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount64(x):
    """Bit count of a uint64 array. np.bitwise_count needs numpy >= 2.0; the byte table gives the
    same numbers on numpy 1.x (e.g. environments pinned by TensorFlow)."""
    x = np.asarray(x, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return _POP8[np.ascontiguousarray(x).view(np.uint8)].reshape(x.shape + (8,)).sum(axis=-1, dtype=np.uint8)


def write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def plantdoc_manifest(pd_dir, classes, pv_md5, pv_dh):
    rows, bad = [], []
    for split in ("train", "test"):
        for f in sorted((pd_dir / split).rglob("*")):
            if not f.is_file():
                continue
            r = inspect(f)
            pcls = f.parent.name
            mapped, conf = PLANTDOC_MAP.get(pcls, ("", ""))
            r.update(path=f.relative_to(pd_dir).as_posix(), plantdoc_class=pcls, plantdoc_split=split,
                     mapped_class=mapped, mapped_class_idx=classes.index(mapped) if mapped else "",
                     mapping_confidence=conf or "unmapped", shared=bool(mapped))
            if not r["ok"]:
                bad.append(r)
            else:
                r["exact_overlap_with_plantvillage"] = r["md5"] in pv_md5 or r["dhash"] in pv_dh
            rows.append(r)
    return rows, bad


def plantdoc_dedup(rows, links):
    """Group copies of one photo inside PlantDoc and decide which rows to evaluate on.

    eval_status: ok | duplicate_dropped (another copy is kept) | label_conflict (copies sit in
    different mapped classes, all dropped) | not_shared | corrupt.
    Kept copy of a duplicate set: PlantDoc test folder first, then path order.
    """
    idx = {r["path"]: i for i, r in enumerate(rows)}
    uf = UnionFind(len(rows))
    for l in links:
        if l["path_a"] in idx and l["path_b"] in idx:
            uf.union(idx[l["path_a"]], idx[l["path_b"]])
    members = collections.defaultdict(list)
    for i, r in enumerate(rows):
        members[uf.find(i)].append(r)
    n = 0
    for ms in members.values():
        gid = ""
        if len(ms) > 1:
            n += 1
            gid = f"pd{n:04d}"
        for r in ms:
            r["dup_group"] = gid
            r["dup_set_size"] = len(ms)
        classes = {r["mapped_class"] for r in ms if r["ok"]}
        keep = min((r for r in ms if r["ok"] and r["shared"]),
                   key=lambda r: (r["plantdoc_split"] != "test", r["path"]), default=None)
        for r in ms:
            if not r["ok"]:
                r["eval_status"] = "corrupt"
            elif not r["shared"]:
                r["eval_status"] = "not_shared"
            elif len(classes) > 1:
                r["eval_status"] = "label_conflict"
            elif r is not keep:
                r["eval_status"] = "duplicate_dropped"
            else:
                r["eval_status"] = "ok"
            r["use_for_eval"] = r["eval_status"] == "ok"
    return n


def write_report(path, st, classes):
    L = []
    A = L.append
    A("# Dataset report (generated by prepare_dataset.py)\n")
    A("Do not edit by hand: re-run the script. Seed = %d, split = 70/15/15 by leaf group, stratified per class.\n" % st["seed"])
    n = st["nested_copy"]
    sl = st["same_leaf_links"]
    A("## 1. What is in the repository\n")
    A("| Item | Value |\n|---|---|")
    A("| Files in `plant_doctor/Dataset/<class>/` | %d |" % st["files_scanned_top_level"])
    A("| Classes | %d |" % st["num_classes"])
    if n.get("exists"):
        A("| Nested copy `Dataset/Dataset/` | %d files, %d byte-identical to the top-level copy, %d different/missing |" % (n["files"], n["identical_to_top_level"], n["different_or_missing"]))
    A("| Corrupt / non-image files | %d |" % st["corrupt"])
    A("| Exact duplicates removed (same md5) | %d |" % st["exact_duplicates_removed"])
    A("| **Usable images** | **%d** |" % st["usable_images"])
    A("| Source photos (file name without UUID, augmentation, `copy N`, `Leaf N.M` suffix) | %d |" % st["name_groups"])
    A("| **Leaf groups** (source photos + same-leaf links) | **%d** |" % st["leaf_groups"])
    A("| Same-leaf links applied: ORB (inliers >= %d) / manual same / manual different (veto) | %d / %d / %d |" % (sl["min_inliers"], sl["orb_links_applied"], sl["manual_same_leaf"], sl["manual_different_leaf"]))
    A("| Largest leaf group | %d images |" % st["max_group_size"])
    A("| Pre-augmented files (flip / rotate / etc. in file name) | %d |" % st["augmented_images"])
    A("| Class imbalance (largest / smallest class) | %s x |" % st["imbalance_ratio_max_over_min"])
    A("| Class order identical to legacy `treatments.json` | %s |\n" % st["class_order_matches_legacy_treatments_json"])
    A("## 2. Images per class and split\n")
    A("`Val orig` / `Test orig` = rows in `val_original.csv` / `test_original.csv` (no pre-augmented copies). Report the main results on these.\n")
    A("| Class | Raw | Usable | Train | Val | Test | Val orig | Test orig | Leaf groups | Largest group |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c, v in st["per_class"].items():
        A("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %d |" % (c, v["raw"], v["usable"], v["train"], v["val"], v["test"], v["val_original"], v["test_original"], v["groups"], v["largest_group"]))
    ps = st["per_split"]
    A("| **Total** | %d | %d | %d | %d | %d | %d | %d | %d | |\n" % (st["files_scanned_top_level"], st["usable_images"], ps["train"]["images"], ps["val"]["images"], ps["test"]["images"], ps["val"]["original"], ps["test"]["original"], st["leaf_groups"]))
    A("Augmented files per split: train %d, val %d, test %d.\n" % (ps["train"]["augmented"], ps["val"]["augmented"], ps["test"]["augmented"]))
    lk = st["leakage"]
    A("## 3. Data-leakage checks (after splitting)\n")
    A("| Check | Violations |\n|---|---:|")
    A("| Leaf group present in more than one split | %d |" % lk["groups_in_more_than_one_split"])
    A("| Identical file (md5) in more than one split | %d |" % lk["md5_in_more_than_one_split"])
    A("| Same source photo in more than one split | %d |" % lk["source_leaf_in_more_than_one_split"])
    A("| ORB same-leaf link (inliers >= %d) across splits | %d |" % (sl["min_inliers"], lk["orb_same_leaf_links_across_splits"]))
    h = lk["dhash_cross_split_pairs_by_max_hamming"]
    A("| dHash near-duplicate pairs across splits, Hamming <= 0 / 1 / 2 / 3 / 4 | %s / %s / %s / %s / %s |" % (h[0], h[1], h[2], h[3], h[4]))
    A("| ... of which reviewed by eye | %s |\n" % ", ".join("%s: %d" % kv for kv in sorted(lk["dhash_cross_split_pairs_review"].items())) if lk["dhash_cross_split_pairs_review"] else "| ... of which reviewed by eye | none left |\n")
    A("Every remaining cross-split dHash pair is listed in `manifests/cross_split_near_duplicates.csv` with its review decision "
      "(`near_duplicate_review.csv`). See section 6 for how the same-leaf links were found and checked.\n")
    pd = st.get("plantdoc")
    if pd:
        A("## 4. PlantDoc (external test set)\n")
        A("| Item | Value |\n|---|---|")
        A("| Images (train + test folders) | %d (corrupt: %d) |" % (pd["images"], pd["corrupt"]))
        A("| Images in classes shared with our dataset | %d (PlantDoc train folder: %d, PlantDoc test folder: %d) |" % (pd["shared_class_images"], pd["per_split"]["train"], pd["per_split"]["test"]))
        A("| Images in PlantDoc-only classes (excluded) | %d |" % pd["unmapped_images"])
        A("| Exact / dHash-identical overlap with our dataset | %d |" % pd["exact_overlap_with_plantvillage"])
        A("| Duplicate sets inside PlantDoc (same photo; md5-identical sets) | %d (%d) |" % (pd["duplicate_sets"], pd["duplicate_sets_md5"]))
        es = pd["eval_status"]
        A("| Shared-class images dropped: extra copy of a duplicate / copies with conflicting labels | %d / %d |" % (es.get("duplicate_dropped", 0), es.get("label_conflict", 0)))
        A("| **Images used for external evaluation** (`plantdoc_eval.csv`) | **%d** (PlantDoc train folder: %d, test folder: %d) |\n" % (pd["eval_images"], pd["eval_per_split"]["train"], pd["eval_per_split"]["test"]))
        A("Shared classes and image counts:\n")
        A("| Our class | PlantDoc images | Used for evaluation |\n|---|---:|---:|")
        for c, k in sorted(pd["per_mapped_class"].items()):
            A("| %s | %d | %d |" % (c, k, pd["eval_per_mapped_class"].get(c, 0)))
        A("\nThe same photo appears under different PlantDoc labels in these folder combinations (all copies excluded): " + "; ".join(pd["label_conflict_sets"]) + ".\n")
        A("Our classes with **no** PlantDoc counterpart (cannot be evaluated externally): " + ", ".join("`%s`" % c for c in pd["plantvillage_classes_without_plantdoc"]) + ".\n")
        A("PlantDoc-only classes (excluded from evaluation): " + ", ".join(pd["plantdoc_only_classes"]) + ".\n")
    A(REVIEW_NOTES)
    open(path, "w", encoding="utf-8").write("\n".join(L))


REVIEW_NOTES = """## 5. PlantDoc class-mapping review

The five name-only mappings were checked on 18 random images per folder (seed 5, both PlantDoc folders):

| PlantDoc folder | Our class | Images | Verdict |
|---|---|---:|---|
| Apple leaf | Apple___healthy | 91 | Correct: healthy apple foliage. Noise: about a third of the sample are stock photos where the apple fruit is the main subject. |
| Bell_pepper leaf spot | Pepper__bell___Bacterial_spot | 71 | Correct: bacterial-spot lesions on pepper leaves (one image is a Xanthomonas slide). |
| Bell_pepper leaf | Pepper__bell___healthy | 61 | Correct: mostly healthy pepper plants. Noise: some whole-plant shots with yellowing, one black-pepper (Piper) stock photo. |
| Corn leaf blight | Corn_(maize)___Northern_Leaf_Blight | 192 | Correct: long cigar-shaped NLB lesions. Noise: a few images look like rust or gray leaf spot. |
| Tomato leaf | Tomato_healthy | 63 | Correct: healthy tomato foliage. Noise: drawings/silhouettes and whole-plant scenes. |

All five are kept (`mapping_confidence = verified`). The noise is a property of PlantDoc (web-scraped), not of the mapping; it lowers external scores for every model equally.

## 6. How same-leaf images were found

1. **Manual review of the 27 cross-split dHash pairs** (Hamming <= 4) of the first split: 21 were the same leaf photographed twice, 6 were different leaves (`near_duplicate_review.csv`).
2. **File-name variants.** The review showed two naming patterns that the first grouping missed: `... copy`, `... copy 2` (crops of one field photo, Corn classes) and `Leaf 388.1`, `Leaf 35.1 Day 13` (re-shots of one leaf, Tomato classes). They are now part of the source-photo name.
3. **Re-shots under other photo numbers** (`JR_HL 8690` / `JR_HL 8692`). `find_same_leaf.py` scores candidate pairs inside each class (photo numbers 1-5 apart, or dHash <= 12) with ORB keypoints + RANSAC. Visual calibration on random samples: pairs with >= 10 inliers were almost always the same leaf, also at dHash 11-16; random pairs of unrelated photos reach >= 10 inliers in 0.3% of cases, mostly texture-only Corn close-ups. A false link only makes a group larger, so it cannot cause leakage.

**Known limit:** same-leaf photos whose numbers are far apart and whose dHash differs by more than 12 are not searched (an all-pairs search is ~25 M pairs). Random sampling found a few such pairs, so the test set can still contain a small number of leaves also seen in training. A CNN-embedding nearest-neighbour search on a GPU would close this gap.
"""


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=str(root / "plant_doctor" / "Dataset"))
    ap.add_argument("--plantdoc-dir", default=None)
    ap.add_argument("--out-dir", default=str(root / "experiments" / "dataset"))
    ap.add_argument("--seed", type=int, default=SEED)
    here = Path(__file__).resolve().parent
    ap.add_argument("--links", default=str(here / "same_leaf_links.csv"), help="from find_same_leaf.py")
    ap.add_argument("--review", default=str(here / "near_duplicate_review.csv"), help="manual visual decisions")
    ap.add_argument("--plantdoc-links", default=str(here / "plantdoc_duplicate_links.csv"), help="from find_same_leaf.py")
    a = ap.parse_args()
    ds, out = Path(a.dataset_dir), Path(a.out_dir)

    print("1/6 scanning + hashing PlantVillage images ...", flush=True)
    classes, recs = scan_plantvillage(ds)
    nested = verify_nested(ds, recs)
    legacy = json.load(open(root / "plant_doctor" / "treatments.json"))["class_names"]

    print("2/6 corrupt files + exact duplicates ...", flush=True)
    removed, good = [], []
    for r in recs:
        if not r["ok"]:
            removed.append({"path": r["rel"], "class": r["cls"], "reason": "corrupt_or_not_image", "detail": r["err"]})
    first_by_md5 = {}
    for r in sorted((x for x in recs if x["ok"]), key=lambda x: x["rel"]):
        if r["md5"] in first_by_md5:
            removed.append({"path": r["rel"], "class": r["cls"], "reason": "exact_duplicate",
                            "detail": "same md5 as " + first_by_md5[r["md5"]]})
        else:
            first_by_md5[r["md5"]] = r["rel"]
            good.append(r)

    print("3/6 building leaf groups ...", flush=True)
    uf = UnionFind(len(good))
    key_first, dh_first = {}, {}
    for i, r in enumerate(good):
        r["gkey"], r["is_aug"] = group_key(r["cls"], r["name"])
        for table, k in ((key_first, r["gkey"]), (dh_first, (r["cls"], r["dhash"]))):
            if k in table:
                uf.union(i, table[k])
            else:
                table[k] = i
    # Same-leaf links: manual visual review (near_duplicate_review.csv) + ORB links (same_leaf_links.csv).
    # A manual "different_leaf" decision vetoes the automatic link for that exact pair only.
    idx = {r["rel"]: i for i, r in enumerate(good)}
    review = read_links(a.review)
    veto = {frozenset((l["path_a"], l["path_b"])) for l in review if l["decision"] == "different_leaf"}
    n_review_same = n_orb = 0
    for l in review:
        if l["decision"] == "same_leaf" and l["path_a"] in idx and l["path_b"] in idx:
            uf.union(idx[l["path_a"]], idx[l["path_b"]])
            n_review_same += 1
    orb_links = read_links(a.links)
    for l in orb_links:
        if (int(l["inliers"]) >= MIN_INLIERS and l["path_a"] in idx and l["path_b"] in idx
                and frozenset((l["path_a"], l["path_b"])) not in veto):
            uf.union(idx[l["path_a"]], idx[l["path_b"]])
            n_orb += 1
    if not orb_links:
        print("WARNING: no same_leaf_links.csv found; run find_same_leaf.py first", flush=True)
    # all files of one dropped exact duplicate belong to the kept file's group already (same md5, same class)
    gid_of_root = {}
    for i, r in enumerate(good):
        root_i = uf.find(i)
        r["group_id"] = gid_of_root.setdefault(root_i, f"g{len(gid_of_root):05d}")
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in good:
        groups[r["cls"]][r["group_id"]].append(r)

    print("4/6 group-aware stratified split ...", flush=True)
    assign = split_groups(groups, a.seed)
    for r in good:
        r["split"] = assign[r["group_id"]]
        r["class_idx"] = classes.index(r["cls"])
        r["path"] = r["rel"]
        r["class"] = r["cls"]
        r["is_augmented"] = int(r["is_aug"])
        r["source_key"] = r["gkey"].split("|", 1)[1]
        r["width"], r["height"] = r["w"], r["h"]

    print("5/6 leakage checks ...", flush=True)
    split_of_group = collections.defaultdict(set)
    split_of_md5 = collections.defaultdict(set)
    split_of_src = collections.defaultdict(set)
    for r in good:
        split_of_group[r["group_id"]].add(r["split"])
        split_of_md5[r["md5"]].add(r["split"])
        split_of_src[r["gkey"]].add(r["split"])
    split_of = {r["rel"]: r["split"] for r in good}
    leak = {
        "groups_in_more_than_one_split": sum(len(s) > 1 for s in split_of_group.values()),
        "md5_in_more_than_one_split": sum(len(s) > 1 for s in split_of_md5.values()),
        "source_leaf_in_more_than_one_split": sum(len(s) > 1 for s in split_of_src.values()),
        "orb_same_leaf_links_across_splits": sum(
            int(l["inliers"]) >= MIN_INLIERS and l["path_a"] in split_of and l["path_b"] in split_of
            and split_of[l["path_a"]] != split_of[l["path_b"]] for l in orb_links),
    }
    hits, nd_pairs = near_dup_cross_split(good)
    leak["dhash_cross_split_pairs_by_max_hamming"] = hits
    decision = {frozenset((l["path_a"], l["path_b"])): l["decision"] for l in review}
    nd_rows = []
    for x, y, d in nd_pairs:
        nd_rows.append({"class": x["cls"], "path_a": x["rel"], "split_a": x["split"], "path_b": y["rel"],
                        "split_b": y["split"], "hamming": d,
                        "review": decision.get(frozenset((x["rel"], y["rel"])), "not_reviewed")})
    nd_rows.sort(key=lambda r: (r["hamming"], r["class"], r["path_a"]))
    leak["dhash_cross_split_pairs_review"] = dict(collections.Counter(r["review"] for r in nd_rows))
    if any(r["review"] != "different_leaf" for r in nd_rows):
        print("WARNING: cross-split dHash pairs not reviewed as different leaves; add them to "
              "near_duplicate_review.csv and re-run", flush=True)

    print("6/6 writing manifests ...", flush=True)
    cols = ["path", "class", "class_idx", "group_id", "split", "is_augmented", "md5", "width", "height",
            "source_key"]
    mdir = out / "manifests"
    write_csv(mdir / "all.csv", good, cols)
    for s in RATIOS:
        write_csv(mdir / f"{s}.csv", [r for r in good if r["split"] == s], cols)
    for s in ("val", "test"):  # main results are reported on these (no pre-augmented copies)
        write_csv(mdir / f"{s}_original.csv", [r for r in good if r["split"] == s and not r["is_aug"]], cols)
    write_csv(mdir / "removed_files.csv", removed, ["path", "class", "reason", "detail"])
    write_csv(mdir / "cross_split_near_duplicates.csv", nd_rows,
              ["class", "path_a", "split_a", "path_b", "split_b", "hamming", "review"])

    # per-class / per-split statistics
    stats = {"seed": a.seed, "ratios": RATIOS, "num_classes": len(classes), "nested_copy": nested,
             "files_scanned_top_level": len(recs), "corrupt": sum(not r["ok"] for r in recs),
             "exact_duplicates_removed": sum(x["reason"] == "exact_duplicate" for x in removed),
             "usable_images": len(good), "leaf_groups": len({r["group_id"] for r in good}),
             "name_groups": len({r["gkey"] for r in good}),
             "same_leaf_links": {"min_inliers": MIN_INLIERS, "orb_links_applied": n_orb,
                                 "manual_same_leaf": n_review_same, "manual_different_leaf": len(veto)},
             "augmented_images": sum(r["is_aug"] for r in good),
             "class_order_matches_legacy_treatments_json": classes == legacy,
             "leakage": leak, "per_class": {}, "per_split": {}}
    for c in classes:
        rs = [r for r in good if r["cls"] == c]
        sizes = collections.Counter(r["group_id"] for r in rs)
        stats["per_class"][c] = {"raw": sum(r["cls"] == c for r in recs), "usable": len(rs),
                                 **{s: sum(r["split"] == s for r in rs) for s in RATIOS},
                                 **{s + "_original": sum(r["split"] == s and not r["is_aug"] for r in rs)
                                    for s in ("val", "test")},
                                 "groups": len(sizes), "largest_group": max(sizes.values())}
    for s in RATIOS:
        rs = [r for r in good if r["split"] == s]
        stats["per_split"][s] = {"images": len(rs), "augmented": sum(r["is_aug"] for r in rs),
                                 "original": sum(not r["is_aug"] for r in rs),
                                 "groups": len({r["group_id"] for r in rs})}
    counts = [v["usable"] for v in stats["per_class"].values()]
    stats["imbalance_ratio_max_over_min"] = round(max(counts) / min(counts), 1)
    stats["max_group_size"] = max(len(v) for g in groups.values() for v in g.values())
    json.dump({"classes": classes, "num_classes": len(classes),
               "plantdoc_to_plantvillage": {k: {"class": v[0], "confidence": v[1]} for k, v in PLANTDOC_MAP.items()}},
              open(out / "class_mapping.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    pd_stats = None
    if a.plantdoc_dir:
        pdr, pd_bad = plantdoc_manifest(Path(a.plantdoc_dir), classes, {r["md5"] for r in recs},
                                        {r["dhash"] for r in good})
        n_dup_sets = plantdoc_dedup(pdr, read_links(a.plantdoc_links))
        pcols = ["path", "plantdoc_split", "plantdoc_class", "mapped_class", "mapped_class_idx",
                 "mapping_confidence", "shared", "md5", "width", "height", "ok",
                 "dup_group", "dup_set_size", "eval_status", "use_for_eval"]
        for r in pdr:
            r["width"], r["height"] = r["w"], r["h"]
        write_csv(mdir / "plantdoc.csv", pdr, pcols)
        write_csv(mdir / "plantdoc_eval.csv", [r for r in pdr if r["use_for_eval"]], pcols)
        shared = [r for r in pdr if r["shared"] and r["ok"]]
        ev = [r for r in pdr if r["use_for_eval"]]
        pd_stats = {"images": len(pdr), "corrupt": len(pd_bad),
                    "shared_class_images": len(shared),
                    "unmapped_images": sum(not r["shared"] for r in pdr),
                    "exact_overlap_with_plantvillage": sum(bool(r.get("exact_overlap_with_plantvillage")) for r in pdr),
                    "per_split": {s: sum(r["plantdoc_split"] == s for r in shared) for s in ("train", "test")},
                    "per_mapped_class": dict(collections.Counter(r["mapped_class"] for r in shared)),
                    "duplicate_sets": n_dup_sets,
                    "duplicate_sets_md5": sum(v > 1 for v in collections.Counter(r["md5"] for r in pdr).values()),
                    "eval_status": dict(collections.Counter(r["eval_status"] for r in pdr)),
                    "eval_images": len(ev),
                    "eval_per_split": {s: sum(r["plantdoc_split"] == s for r in ev) for s in ("train", "test")},
                    "eval_per_mapped_class": dict(collections.Counter(r["mapped_class"] for r in ev)),
                    "label_conflict_sets": sorted({" vs ".join(sorted({x["plantdoc_class"] for x in pdr if x["dup_group"] == r["dup_group"]}))
                                                   for r in pdr if r["eval_status"] == "label_conflict"}),
                    "plantvillage_classes_without_plantdoc": [c for c in classes if c not in {v[0] for v in PLANTDOC_MAP.values()}],
                    "plantdoc_only_classes": sorted({r["plantdoc_class"] for r in pdr if not r["shared"]})}
        stats["plantdoc"] = pd_stats
    json.dump(stats, open(out / "stats.json", "w"), indent=2, default=str)
    write_report(out / "DATASET_REPORT.md", stats, classes)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("per_class",)}, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
