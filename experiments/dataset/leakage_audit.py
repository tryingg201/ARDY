#!/usr/bin/env python3
"""Independent data-leakage audit of the frozen split. Reads images and manifests, writes only
LEAKAGE_REPORT.md and leakage_audit.json (plus a CSV of every flagged pair).

    python experiments/dataset/leakage_audit.py --plantdoc-dir data/external/PlantDoc-Dataset

Checks that do not rely on prepare_dataset.py's own bookkeeping:
  1. md5 recomputed from the image bytes: identical file in two splits.
  2. dHash under all 8 rotations/flips: a rotated or mirrored copy under another file name
     in two splits (catches copies that the name-based groups and plain dHash miss).
  3. Residual same-leaf estimate: a seeded random sample of test_original images is matched
     with ORB + RANSAC against every training photo of the same class; hits are listed for review.
  4. PlantDoc vs PlantVillage: md5 and rotation/flip-aware dHash between plantdoc_eval.csv and
     every PlantVillage image (a web image copied from PlantVillage would leak into the external set).
Runtime: ~6 min on 2 CPU cores. Needs opencv-python-headless.
"""
import argparse, collections, csv, hashlib, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import find_same_leaf as fsl  # noqa: E402  (ORB features / inliers, same settings as the links)

ROOT = HERE.parents[1]
DIHEDRAL_MAX_HAMMING = 4
RESIDUAL_SAMPLE = 400          # test_original images matched against all training photos
RESIDUAL_SEED = 2026
ORB_MIN_INLIERS = 10           # same threshold as prepare_dataset.MIN_INLIERS


def load(name):
    with open(HERE / "manifests" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dihedral_hashes(path):
    """md5 and the 8 dHashes (rotations 0/90/180/270, each with and without mirror)."""
    raw = Path(path).read_bytes()
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((64, 64), Image.LANCZOS))
    out = []
    for k in range(4):
        r = np.rot90(g, k)
        for v in (r, r[:, ::-1]):
            small = np.asarray(Image.fromarray(np.ascontiguousarray(v)).resize((9, 8), Image.LANCZOS), dtype=np.int16)
            bits = (small[:, 1:] > small[:, :-1]).flatten()
            out.append(int("".join("1" if b else "0" for b in bits), 2))
    return hashlib.md5(raw).hexdigest(), out


def _hash_job(p):
    return p, dihedral_hashes(p)


def hash_all(paths, workers):
    with Pool(workers) as pool:
        return dict(pool.imap(_hash_job, paths, chunksize=64))


def min_dihedral_distance(query8, base):
    """query8: 8 hashes of one image; base: uint64 array of plain (rotation-0) hashes."""
    q = np.array(query8, dtype=np.uint64)[:, None]
    return fsl.pp.popcount64(q ^ base[None, :]).min(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=str(ROOT / "plant_doctor" / "Dataset"))
    ap.add_argument("--plantdoc-dir", default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    ds = Path(a.dataset_dir)
    t0 = time.time()
    rows = {s: load(f"{s}.csv") for s in ("train", "val", "test")}
    allr = [r for v in rows.values() for r in v]
    res = {"split_sizes": {s: len(v) for s, v in rows.items()}}
    flagged = []

    print("1-2/4 hashing every PlantVillage image (md5 + 8 dHashes) ...", flush=True)
    H = hash_all([str(ds / r["path"]) for r in allr], a.workers)
    for r in allr:
        r["md5_now"], r["dh8"] = H[str(ds / r["path"])]
    res["md5_mismatch_with_manifest"] = sum(r["md5_now"] != r["md5"] for r in allr)
    md5_splits = collections.defaultdict(set)
    for r in allr:
        md5_splits[r["md5_now"]].add(r["split"])
    res["md5_in_two_splits"] = sum(len(s) > 1 for s in md5_splits.values())
    res["md5_duplicates_within_a_split"] = sum(n - 1 for n in collections.Counter(r["md5_now"] for r in allr).values() if n > 1)

    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in allr:
        by[r["class"]][r["split"]].append(r)
    pairs_by_d = collections.Counter()
    for cls, sp in by.items():
        for qa, qb in (("val", "train"), ("test", "train"), ("test", "val")):
            base = np.array([r["dh8"][0] for r in sp[qb]], dtype=np.uint64)
            for q in sp[qa]:
                d = min_dihedral_distance(q["dh8"], base)
                for j in np.nonzero(d <= DIHEDRAL_MAX_HAMMING)[0]:
                    pairs_by_d[int(d[j])] += 1
                    flagged.append({"check": "dihedral_dhash", "class": cls, "path_a": q["path"], "split_a": qa,
                                    "path_b": sp[qb][j]["path"], "split_b": qb, "score": int(d[j]),
                                    "same_group": q["group_id"] == sp[qb][j]["group_id"]})
    res["dihedral_dhash_cross_split_pairs"] = {str(k): pairs_by_d.get(k, 0) for k in range(DIHEDRAL_MAX_HAMMING + 1)}

    print("3/4 residual same-leaf estimate (ORB) ...", flush=True)
    test_orig = load("test_original.csv")
    rnd = random.Random(RESIDUAL_SEED)
    sample = rnd.sample(test_orig, RESIDUAL_SAMPLE)
    # one training photo per source photo name (augmented copies are the same photo)
    train_rep = {}
    for r in sorted(rows["train"], key=lambda r: (r["is_augmented"], "flip" in r["path"].lower(), r["path"])):
        train_rep.setdefault((r["class"], r["source_key"]), r["path"])
    train_by_cls = collections.defaultdict(list)
    for (cls, _), p in train_rep.items():
        train_by_cls[cls].append(p)
    pairs = [(q["path"], p) for q in sample for p in train_by_cls[q["class"]]]
    scores = fsl.score_pairs(ds, pairs, a.workers)
    hits = collections.defaultdict(list)
    for (q, p), s in zip(pairs, scores):
        if s >= ORB_MIN_INLIERS:
            hits[q].append((p, s))
            flagged.append({"check": "orb_residual", "class": q.split("/", 1)[0], "path_a": q, "split_a": "test",
                            "path_b": p, "split_b": "train", "score": s, "same_group": False})
    res["residual"] = {"sampled_test_original_images": RESIDUAL_SAMPLE, "seed": RESIDUAL_SEED,
                       "training_photos_compared": len(pairs), "min_inliers": ORB_MIN_INLIERS,
                       "test_images_with_any_orb_match": len(hits),
                       "test_images_with_match_per_class": dict(collections.Counter(q.split("/", 1)[0] for q in hits)),
                       "max_inliers": max((s for v in hits.values() for _, s in v), default=0)}

    if a.plantdoc_dir:
        print("4/4 PlantDoc eval vs PlantVillage ...", flush=True)
        pd_dir = Path(a.plantdoc_dir)
        ev = load("plantdoc_eval.csv")
        PH = hash_all([str(pd_dir / r["path"]) for r in ev], a.workers)
        pv_md5 = {r["md5_now"] for r in allr}
        base = np.array([r["dh8"][0] for r in allr], dtype=np.uint64)
        n_md5 = 0
        close = collections.Counter()
        for r in ev:
            m, h8 = PH[str(pd_dir / r["path"])]
            n_md5 += m in pv_md5
            d = min_dihedral_distance(h8, base)
            for j in np.nonzero(d <= DIHEDRAL_MAX_HAMMING)[0]:
                close[int(d[j])] += 1
                flagged.append({"check": "plantdoc_vs_plantvillage", "class": r["mapped_class"], "path_a": r["path"],
                                "split_a": "plantdoc_eval", "path_b": allr[j]["path"], "split_b": allr[j]["split"],
                                "score": int(d[j]), "same_group": False})
        res["plantdoc_eval_vs_plantvillage"] = {"images": len(ev), "md5_identical": n_md5,
                                                "dihedral_dhash_pairs": {str(k): close.get(k, 0) for k in range(DIHEDRAL_MAX_HAMMING + 1)}}
    res["runtime_s"] = round(time.time() - t0)
    json.dump(res, open(HERE / "leakage_audit.json", "w"), indent=2)
    with open(HERE / "manifests" / "leakage_audit_flagged.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["check", "class", "path_a", "split_a", "path_b", "split_b", "score", "same_group"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(flagged)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
