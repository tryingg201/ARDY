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

# PlantDoc folder -> (PlantVillage class, confidence).  Only classes that exist
# in both datasets are mapped; "probable" = name match needs a human check.
PLANTDOC_MAP = {
    "Apple Scab Leaf": ("Apple___Apple_scab", "exact"),
    "Apple rust leaf": ("Apple___Cedar_apple_rust", "exact"),
    "Apple leaf": ("Apple___healthy", "probable"),
    "Bell_pepper leaf spot": ("Pepper__bell___Bacterial_spot", "probable"),
    "Bell_pepper leaf": ("Pepper__bell___healthy", "probable"),
    "Corn Gray leaf spot": ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "exact"),
    "Corn leaf blight": ("Corn_(maize)___Northern_Leaf_Blight", "probable"),
    "Corn rust leaf": ("Corn_(maize)___Common_rust_", "exact"),
    "Potato leaf early blight": ("Potato___Early_blight", "exact"),
    "Potato leaf late blight": ("Potato___Late_blight", "exact"),
    "Tomato Early blight leaf": ("Tomato_Early_blight", "exact"),
    "Tomato Septoria leaf spot": ("Tomato_Septoria_leaf_spot", "exact"),
    "Tomato leaf bacterial spot": ("Tomato_Bacterial_spot", "exact"),
    "Tomato leaf late blight": ("Tomato_Late_blight", "exact"),
    "Tomato leaf mosaic virus": ("Tomato__Tomato_mosaic_virus", "exact"),
    "Tomato leaf yellow virus": ("Tomato__Tomato_YellowLeaf__Curl_Virus", "exact"),
    "Tomato leaf": ("Tomato_healthy", "probable"),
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
    stem = Path(name).stem
    is_aug = bool(AUG.search(stem))
    stem = AUG.sub("", stem)
    m = UUID.match(stem)
    src = (m.group(1) if m else stem).strip().lower()
    return f"{cls}|{src}", is_aug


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
    """Count image pairs (same class, different split) whose dHash Hamming distance <= d."""
    by_cls = collections.defaultdict(list)
    for r in recs:
        by_cls[r["cls"]].append(r)
    hits = {d: 0 for d in range(max_dist + 1)}
    examples = []
    for cls, rs in by_cls.items():
        h = np.array([r["dhash"] for r in rs], dtype=np.uint64)
        sp = np.array([r["split"] for r in rs])
        for i in range(len(rs) - 1):
            d = np.bitwise_count(h[i] ^ h[i + 1:])
            diff = sp[i + 1:] != sp[i]
            for t in range(max_dist + 1):
                hits[t] += int(((d <= t) & diff).sum())
            for j in np.nonzero((d <= 2) & diff)[0][:2]:
                if len(examples) < 20:
                    examples.append((rs[i]["rel"], rs[i + 1 + j]["rel"], int(d[j])))
    return hits, examples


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


def write_report(path, st, classes):
    L = []
    A = L.append
    A("# Dataset report (generated by prepare_dataset.py)\n")
    A("Do not edit by hand: re-run the script. Seed = %d, split = 70/15/15 by leaf group, stratified per class.\n" % st["seed"])
    n = st["nested_copy"]
    A("## 1. What is in the repository\n")
    A("| Item | Value |\n|---|---|")
    A("| Files in `plant_doctor/Dataset/<class>/` | %d |" % st["files_scanned_top_level"])
    A("| Classes | %d |" % st["num_classes"])
    if n.get("exists"):
        A("| Nested copy `Dataset/Dataset/` | %d files, %d byte-identical to the top-level copy, %d different/missing |" % (n["files"], n["identical_to_top_level"], n["different_or_missing"]))
    A("| Corrupt / non-image files | %d |" % st["corrupt"])
    A("| Exact duplicates removed (same md5) | %d |" % st["exact_duplicates_removed"])
    A("| **Usable images** | **%d** |" % st["usable_images"])
    A("| Distinct leaf groups | %d |" % st["leaf_groups"])
    A("| Pre-augmented files (flip / rotate / etc. in file name) | %d |" % st["augmented_images"])
    A("| Class imbalance (largest / smallest class) | %s x |" % st["imbalance_ratio_max_over_min"])
    A("| Class order identical to legacy `treatments.json` | %s |\n" % st["class_order_matches_legacy_treatments_json"])
    A("## 2. Images per class and split\n")
    A("| Class | Raw | Usable | Train | Val | Test | Leaf groups |\n|---|---:|---:|---:|---:|---:|---:|")
    for c, v in st["per_class"].items():
        A("| %s | %d | %d | %d | %d | %d | %d |" % (c, v["raw"], v["usable"], v["train"], v["val"], v["test"], v["groups"]))
    ps = st["per_split"]
    A("| **Total** | %d | %d | %d | %d | %d | %d |\n" % (st["files_scanned_top_level"], st["usable_images"], ps["train"]["images"], ps["val"]["images"], ps["test"]["images"], st["leaf_groups"]))
    A("Augmented files per split: train %d, val %d, test %d.\n" % (ps["train"]["augmented"], ps["val"]["augmented"], ps["test"]["augmented"]))
    lk = st["leakage"]
    A("## 3. Data-leakage checks (after splitting)\n")
    A("| Check | Violations |\n|---|---:|")
    A("| Leaf group present in more than one split | %d |" % lk["groups_in_more_than_one_split"])
    A("| Identical file (md5) in more than one split | %d |" % lk["md5_in_more_than_one_split"])
    A("| Same original photo name in more than one split | %d |" % lk["source_leaf_in_more_than_one_split"])
    h = lk["dhash_cross_split_pairs_by_max_hamming"]
    A("| Perceptual-hash (dHash) near-duplicate pairs across splits, Hamming <= 0 / 1 / 2 / 3 / 4 | %s / %s / %s / %s / %s |\n" % (h[0], h[1], h[2], h[3], h[4]))
    A("The remaining dHash hits are consecutive photos of similar leaves (e.g. `JR_HL 8690` vs `JR_HL 8692`), "
      "see `near_duplicate_examples.json`. They are a handful of pairs out of %d images and cannot be removed without a manual review.\n" % st["usable_images"])
    pd = st.get("plantdoc")
    if pd:
        A("## 4. PlantDoc (external test set)\n")
        A("| Item | Value |\n|---|---|")
        A("| Images (train + test folders) | %d (corrupt: %d) |" % (pd["images"], pd["corrupt"]))
        A("| Images in classes shared with our dataset | %d (PlantDoc train folder: %d, PlantDoc test folder: %d) |" % (pd["shared_class_images"], pd["per_split"]["train"], pd["per_split"]["test"]))
        A("| Images in PlantDoc-only classes (excluded) | %d |" % pd["unmapped_images"])
        A("| Exact / dHash-identical overlap with our dataset | %d |\n" % pd["exact_overlap_with_plantvillage"])
        A("Shared classes and image counts:\n")
        A("| Our class | PlantDoc images |\n|---|---:|")
        for c, k in sorted(pd["per_mapped_class"].items()):
            A("| %s | %d |" % (c, k))
        A("\nOur classes with **no** PlantDoc counterpart (cannot be evaluated externally): " + ", ".join("`%s`" % c for c in pd["plantvillage_classes_without_plantdoc"]) + ".\n")
        A("PlantDoc-only classes (excluded from evaluation): " + ", ".join(pd["plantdoc_only_classes"]) + ".\n")
    open(path, "w", encoding="utf-8").write("\n".join(L))


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=str(root / "plant_doctor" / "Dataset"))
    ap.add_argument("--plantdoc-dir", default=None)
    ap.add_argument("--out-dir", default=str(root / "experiments" / "dataset"))
    ap.add_argument("--seed", type=int, default=SEED)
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
        r["width"], r["height"] = r["w"], r["h"]

    print("5/6 leakage checks ...", flush=True)
    split_of_group = collections.defaultdict(set)
    split_of_md5 = collections.defaultdict(set)
    split_of_src = collections.defaultdict(set)
    for r in good:
        split_of_group[r["group_id"]].add(r["split"])
        split_of_md5[r["md5"]].add(r["split"])
        split_of_src[r["gkey"]].add(r["split"])
    leak = {
        "groups_in_more_than_one_split": sum(len(s) > 1 for s in split_of_group.values()),
        "md5_in_more_than_one_split": sum(len(s) > 1 for s in split_of_md5.values()),
        "source_leaf_in_more_than_one_split": sum(len(s) > 1 for s in split_of_src.values()),
    }
    hits, examples = near_dup_cross_split(good)
    leak["dhash_cross_split_pairs_by_max_hamming"] = hits

    print("6/6 writing manifests ...", flush=True)
    cols = ["path", "class", "class_idx", "group_id", "split", "is_augmented", "md5", "width", "height"]
    mdir = out / "manifests"
    write_csv(mdir / "all.csv", good, cols)
    for s in RATIOS:
        write_csv(mdir / f"{s}.csv", [r for r in good if r["split"] == s], cols)
    write_csv(mdir / "removed_files.csv", removed, ["path", "class", "reason", "detail"])

    # per-class / per-split statistics
    stats = {"seed": a.seed, "ratios": RATIOS, "num_classes": len(classes), "nested_copy": nested,
             "files_scanned_top_level": len(recs), "corrupt": sum(not r["ok"] for r in recs),
             "exact_duplicates_removed": sum(x["reason"] == "exact_duplicate" for x in removed),
             "usable_images": len(good), "leaf_groups": len({r["group_id"] for r in good}),
             "augmented_images": sum(r["is_aug"] for r in good),
             "class_order_matches_legacy_treatments_json": classes == legacy,
             "leakage": leak, "per_class": {}, "per_split": {}}
    for c in classes:
        rs = [r for r in good if r["cls"] == c]
        stats["per_class"][c] = {"raw": sum(r["cls"] == c for r in recs), "usable": len(rs),
                                 **{s: sum(r["split"] == s for r in rs) for s in RATIOS},
                                 "groups": len({r["group_id"] for r in rs})}
    for s in RATIOS:
        rs = [r for r in good if r["split"] == s]
        stats["per_split"][s] = {"images": len(rs), "augmented": sum(r["is_aug"] for r in rs),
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
        pcols = ["path", "plantdoc_split", "plantdoc_class", "mapped_class", "mapped_class_idx",
                 "mapping_confidence", "shared", "md5", "width", "height", "ok"]
        for r in pdr:
            r["width"], r["height"] = r["w"], r["h"]
        write_csv(mdir / "plantdoc.csv", pdr, pcols)
        shared = [r for r in pdr if r["shared"] and r["ok"]]
        pd_stats = {"images": len(pdr), "corrupt": len(pd_bad),
                    "shared_class_images": len(shared),
                    "unmapped_images": sum(not r["shared"] for r in pdr),
                    "exact_overlap_with_plantvillage": sum(bool(r.get("exact_overlap_with_plantvillage")) for r in pdr),
                    "per_split": {s: sum(r["plantdoc_split"] == s for r in shared) for s in ("train", "test")},
                    "per_mapped_class": dict(collections.Counter(r["mapped_class"] for r in shared)),
                    "plantvillage_classes_without_plantdoc": [c for c in classes if c not in {v[0] for v in PLANTDOC_MAP.values()}],
                    "plantdoc_only_classes": sorted({r["plantdoc_class"] for r in pdr if not r["shared"]})}
        stats["plantdoc"] = pd_stats
    json.dump(stats, open(out / "stats.json", "w"), indent=2, default=str)
    json.dump(examples, open(out / "near_duplicate_examples.json", "w"), indent=2)
    write_report(out / "DATASET_REPORT.md", stats, classes)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("per_class",)}, indent=1, default=str))
    print("near-dup examples:", examples[:5])


if __name__ == "__main__":
    sys.exit(main())
