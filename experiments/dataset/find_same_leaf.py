#!/usr/bin/env python3
"""Find images of the same physical leaf (PlantVillage) and the same photo (PlantDoc).

Why: PlantVillage often has several photos of one leaf under different file
numbers (e.g. `JR_HL 8690` / `JR_HL 8692`). The name-based leaf groups in
prepare_dataset.py cannot see this, and dHash <= 4 only catches near-identical
shots. This script verifies candidate pairs geometrically (ORB keypoints +
RANSAC similarity transform) and writes the links that prepare_dataset.py reads.

    python experiments/dataset/find_same_leaf.py --plantdoc-dir data/external/PlantDoc-Dataset

Outputs (committed, so the split is reproducible without OpenCV):
    same_leaf_links.csv            PlantVillage pairs with ORB inliers >= KEEP_MIN_INLIERS
    plantdoc_duplicate_links.csv   PlantDoc pairs that are the same photo (md5 or dHash+ORB)

Runtime: ~4 min on 2 CPU cores. Needs opencv-python-headless (see requirements.txt).
Nothing inside plant_doctor/ or the PlantDoc clone is modified.
"""
import argparse, collections, csv, re, sys, time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_dataset as pp  # noqa: E402

SEQ_MAX_GAP = 5          # candidate: same name prefix, photo numbers differ by 1..5
CAND_MAX_DHASH = 12      # candidate: any two leaves of a class with dHash distance <= 12
KEEP_MIN_INLIERS = 8     # rows written to same_leaf_links.csv (prepare_dataset uses its own threshold)
PD_MAX_DHASH = 10        # PlantDoc candidate pairs
PD_MIN_INLIERS = 20      # PlantDoc: same photo (re-encoded / watermarked) if inliers >= 20
NUM = re.compile(r"^(.*?)(\d+)(\D*)$")

_ROOT, _FEATS = None, {}


def _init(root, feats):
    global _ROOT, _FEATS
    cv2.setNumThreads(1)
    _ROOT, _FEATS = root, feats


def features(rel):
    g = cv2.imread(str(_ROOT / rel), cv2.IMREAD_GRAYSCALE)
    if g is None:  # e.g. GIF/PNG that OpenCV cannot read: fall back to PIL
        with Image.open(_ROOT / rel) as im:
            g = np.asarray(im.convert("L"))
    g = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
    kp, des = cv2.ORB_create(nfeatures=600, fastThreshold=10).detectAndCompute(g, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return rel, pts, des


def inliers(pair):
    a, b = pair
    ka, da = _FEATS[a]
    kb, db = _FEATS[b]
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        return 0
    good = [m[0] for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 6:
        return 0
    src = ka[[m.queryIdx for m in good]]
    dst = kb[[m.trainIdx for m in good]]
    cv2.setRNGSeed(0)
    _, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0,
                                         maxIters=2000, confidence=0.995)
    return int(inl.sum()) if inl is not None else 0


def score_pairs(root, pairs, workers):
    paths = sorted({p for ab in pairs for p in ab})
    with Pool(workers, initializer=_init, initargs=(root, {})) as pool:
        feats = {r: (k, d) for r, k, d in pool.imap(features, paths, chunksize=64)}
    with Pool(workers, initializer=_init, initargs=(root, feats)) as pool:
        return list(pool.imap(inliers, pairs, chunksize=256))


def hamming(a, b):
    return bin(a ^ b).count("1")


def plantvillage_links(ds, workers):
    _, recs = pp.scan_plantvillage(ds)
    seen, good = set(), []
    for r in sorted((x for x in recs if x["ok"]), key=lambda x: x["rel"]):  # same de-dup as prepare_dataset
        if r["md5"] not in seen:
            seen.add(r["md5"])
            good.append(r)
    # one representative image per name group: prefer the original, then a non-flipped copy
    rep = {}
    for r in good:
        key, is_aug = pp.group_key(r["cls"], r["name"])
        rank = (is_aug, "flip" in r["name"].lower(), r["rel"])
        if key not in rep or rank < rep[key][0]:
            rep[key] = (rank, r)
    reps = [r for _, r in rep.values()]
    print(f"  {len(good)} usable images, {len(reps)} name groups", flush=True)

    cand = {}
    seq = collections.defaultdict(dict)
    for r in reps:
        src = pp.group_key(r["cls"], r["name"])[0].split("|", 1)[1]
        m = NUM.match(src)
        if m:
            seq[(r["cls"], m.group(1), m.group(3))][int(m.group(2))] = r
    for d in seq.values():
        for n, r in d.items():
            for gap in range(1, SEQ_MAX_GAP + 1):
                if n + gap in d:
                    a, b = sorted((r["rel"], d[n + gap]["rel"]))
                    cand[(a, b)] = {"method": "sequential", "numgap": gap}
    by_cls = collections.defaultdict(list)
    for r in reps:
        by_cls[r["cls"]].append(r)
    for rs in by_cls.values():
        h = np.array([r["dhash"] for r in rs], dtype=np.uint64)
        for i in range(len(rs) - 1):
            for j in np.nonzero(np.bitwise_count(h[i] ^ h[i + 1:]) <= CAND_MAX_DHASH)[0]:
                a, b = sorted((rs[i]["rel"], rs[i + 1 + j]["rel"]))
                c = cand.setdefault((a, b), {"method": "dhash", "numgap": ""})
                if c["method"] == "sequential":
                    c["method"] = "sequential+dhash"
    dh = {r["rel"]: r["dhash"] for r in reps}
    pairs = sorted(cand)
    print(f"  {len(pairs)} candidate pairs, scoring with ORB ...", flush=True)
    t = time.time()
    scores = score_pairs(ds, pairs, workers)
    print(f"  done in {time.time() - t:.0f} s", flush=True)
    rows = []
    for (a, b), s in zip(pairs, scores):
        if s >= KEEP_MIN_INLIERS:
            rows.append({"path_a": a, "path_b": b, "class": a.split("/", 1)[0], "method": cand[(a, b)]["method"],
                         "numgap": cand[(a, b)]["numgap"], "dhash_dist": hamming(dh[a], dh[b]), "inliers": s})
    return rows, len(pairs)


def plantdoc_links(pd_dir, workers):
    recs = []
    for split in ("train", "test"):
        for f in sorted((pd_dir / split).rglob("*")):
            if f.is_file():
                r = pp.inspect(f)
                if r["ok"]:
                    r["rel"] = f.relative_to(pd_dir).as_posix()
                    recs.append(r)
    pairs, same_md5, by_md5 = [], set(), collections.defaultdict(list)
    for r in recs:
        by_md5[r["md5"]].append(r["rel"])
    for rels in by_md5.values():
        for i in range(len(rels)):
            for j in range(i + 1, len(rels)):
                same_md5.add((rels[i], rels[j]))
    h = np.array([r["dhash"] for r in recs], dtype=np.uint64)
    for i in range(len(recs) - 1):
        d = np.bitwise_count(h[i] ^ h[i + 1:])
        for j in np.nonzero(d <= PD_MAX_DHASH)[0]:
            pairs.append((recs[i]["rel"], recs[i + 1 + j]["rel"], int(d[j])))
    scores = score_pairs(pd_dir, [(a, b) for a, b, _ in pairs], workers)
    rows = []
    for (a, b, d), s in zip(pairs, scores):
        md5 = (a, b) in same_md5
        if md5 or s >= PD_MIN_INLIERS:
            rows.append({"path_a": a, "path_b": b, "same_md5": int(md5), "dhash_dist": d, "inliers": s})
    for a, b in sorted(same_md5):  # identical files whose dHash differs cannot exist, but be explicit
        if not any(r["path_a"] == a and r["path_b"] == b for r in rows):
            rows.append({"path_a": a, "path_b": b, "same_md5": 1, "dhash_dist": 0, "inliers": -1})
    print(f"  PlantDoc: {len(recs)} images, {len(pairs)} candidate pairs, {len(rows)} same-photo links", flush=True)
    return rows


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=str(root / "plant_doctor" / "Dataset"))
    ap.add_argument("--plantdoc-dir", default=None)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out_dir)
    print("PlantVillage same-leaf links ...", flush=True)
    rows, n_cand = plantvillage_links(Path(a.dataset_dir), a.workers)
    pp.write_csv(out / "same_leaf_links.csv", rows,
                 ["path_a", "path_b", "class", "method", "numgap", "dhash_dist", "inliers"])
    print(f"  wrote {len(rows)} links (inliers >= {KEEP_MIN_INLIERS}) out of {n_cand} candidates")
    if a.plantdoc_dir:
        print("PlantDoc duplicate links ...", flush=True)
        pd_rows = plantdoc_links(Path(a.plantdoc_dir), a.workers)
        pp.write_csv(out / "plantdoc_duplicate_links.csv", pd_rows,
                     ["path_a", "path_b", "same_md5", "dhash_dist", "inliers"])


if __name__ == "__main__":
    sys.exit(main())
