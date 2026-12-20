#!/usr/bin/env python3
"""Final checks on the committed manifests. Exit code 0 = everything passed.

    python experiments/dataset/verify_dataset.py                       # PlantVillage only
    python experiments/dataset/verify_dataset.py --plantdoc-dir data/external/PlantDoc-Dataset
    python experiments/dataset/verify_dataset.py --plantdoc-dir ... --hash   # also re-check md5 of every file

Reads only; never writes anything.
"""
import argparse, collections, csv, hashlib, json, sys
from pathlib import Path

LOCKED = ["class_mapping.json"] + [f"manifests/{n}.csv" for n in (
    "train", "val", "test", "all", "val_original", "test_original", "plantdoc", "plantdoc_eval", "removed_files")]
FROZEN_COMMIT = "24f9065ba0e4323fd3611ae6bee306bdcfee536a"  # pinned by experiments/abcl (cache_metadata.json)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FAILS = []


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        FAILS.append(msg)


def load(name):
    with open(HERE / "manifests" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256_lf(path):
    """SHA-256 of the file with CRLF normalised to LF (same bytes as the git blob)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_lock():
    lock = {"frozen_commit": FROZEN_COMMIT, "frozen_on": "2026-12-20",
            "rule": "Do not change these files without agreement of the whole team; see README 'Frozen split'.",
            "num_classes": 23,
            "classes": json.load(open(HERE / "class_mapping.json", encoding="utf-8"))["classes"],
            "files": {f: {"sha256": sha256_lf(HERE / f),
                          "rows": (sum(1 for _ in open(HERE / f, encoding="utf-8")) - 1) if f.endswith(".csv") else None}
                      for f in LOCKED}}
    json.dump(lock, open(HERE / "SPLITS_LOCK.json", "w", encoding="utf-8", newline="\n"), indent=2)
    print("wrote SPLITS_LOCK.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", default=str(ROOT / "plant_doctor" / "Dataset"))
    ap.add_argument("--plantdoc-dir", default=None)
    ap.add_argument("--hash", action="store_true", help="recompute md5 of every image (slow, ~1 min)")
    ap.add_argument("--write-lock", action="store_true", help="re-freeze: only after the team agreed to a change")
    a = ap.parse_args()
    if a.write_lock:
        return write_lock()
    ds = Path(a.dataset_dir)
    stats = json.load(open(HERE / "stats.json"))
    mapping = json.load(open(HERE / "class_mapping.json", encoding="utf-8"))
    classes = mapping["classes"]

    print("== Frozen files (SPLITS_LOCK.json) ==")
    lock = json.load(open(HERE / "SPLITS_LOCK.json", encoding="utf-8"))
    for f, info in lock["files"].items():
        check(sha256_lf(HERE / f) == info["sha256"], f"{f} unchanged since freeze (sha256 {info['sha256'][:12]})")
    check(lock["classes"] == classes and len(classes) == lock["num_classes"], "class order and count match the lock")

    print("== PlantVillage manifests ==")
    allr = load("all.csv")
    sp = {s: load(f"{s}.csv") for s in ("train", "val", "test")}
    orig = {s: load(f"{s}_original.csv") for s in ("val", "test")}
    check(len(allr) == stats["usable_images"], f"all.csv has {len(allr)} rows = usable_images in stats.json")
    check(sum(len(v) for v in sp.values()) == len(allr), "train + val + test = all.csv")
    paths = [r["path"] for r in allr]
    check(len(set(paths)) == len(paths), "no path listed twice")
    check({r["path"] for v in sp.values() for r in v} == set(paths), "split files contain exactly the rows of all.csv")
    for s, v in sp.items():
        check(all(r["split"] == s for r in v), f"{s}.csv: every row has split == {s}")
    missing = [p for p in paths if not (ds / p).is_file()]
    check(not missing, f"every image path exists under {ds} ({len(missing)} missing)")
    if missing:
        print("      first missing:", missing[:3])
    check(all(classes[int(r["class_idx"])] == r["class"] for r in allr), "class_idx matches class_mapping.json order")
    check(all(r["path"].split("/", 1)[0] == r["class"] for r in allr), "class equals the image's folder name")
    check(len(classes) == 23 and set(r["class"] for r in allr) == set(classes), "23 classes, all present")
    for s in ("train", "val", "test"):
        present = {r["class"] for r in sp[s]}
        check(present == set(classes), f"{s}: all 23 classes present")
    by = collections.defaultdict(set)
    split_rows = [r for v in sp.values() for r in v]  # what training code reads
    for col in ("group_id", "md5", "source_key"):
        by.clear()
        for r in split_rows:
            key = (r["class"], r[col]) if col == "source_key" else r[col]
            by[key].add(r["split"])
        check(all(len(v) == 1 for v in by.values()), f"no {col} in more than one split")
    split_of = {r["path"]: r["split"] for r in split_rows}
    links = list(csv.DictReader(open(HERE / "same_leaf_links.csv", encoding="utf-8")))
    review = list(csv.DictReader(open(HERE / "near_duplicate_review.csv", encoding="utf-8")))
    veto = {frozenset((l["path_a"], l["path_b"])) for l in review if l["decision"] == "different_leaf"}
    thr = stats["same_leaf_links"]["min_inliers"]
    bad = [l for l in links if int(l["inliers"]) >= thr and frozenset((l["path_a"], l["path_b"])) not in veto
           and l["path_a"] in split_of and l["path_b"] in split_of and split_of[l["path_a"]] != split_of[l["path_b"]]]
    check(not bad, f"no ORB same-leaf link (inliers >= {thr}) crosses splits")
    bad = [l for l in review if l["decision"] == "same_leaf" and split_of.get(l["path_a"]) != split_of.get(l["path_b"])]
    check(not bad, "manually reviewed same-leaf pairs are in the same split")
    nd = load("cross_split_near_duplicates.csv")
    check(all(r["review"] == "different_leaf" for r in nd), f"all {len(nd)} remaining cross-split dHash pairs were reviewed as different leaves")
    for s in ("val", "test"):
        ok = all(r["is_augmented"] == "0" and r["split"] == s for r in orig[s])
        n_expected = sum(r["is_augmented"] == "0" for r in sp[s])
        check(ok and len(orig[s]) == n_expected, f"{s}_original.csv = the {n_expected} non-augmented rows of {s}.csv")
    removed = load("removed_files.csv")
    check(not ({r["path"] for r in removed} & set(paths)), "removed files are not in any split")
    counts = collections.Counter(r["split"] for r in allr)
    total = len(allr)
    check(all(abs(counts[s] / total - f) < 0.01 for s, f in stats["ratios"].items()),
          "split sizes within 1 point of 70/15/15: " + ", ".join(f"{s} {counts[s] / total:.3f}" for s in ("train", "val", "test")))
    if a.hash:
        wrong = [r["path"] for r in allr if hashlib.md5((ds / r["path"]).read_bytes()).hexdigest() != r["md5"]]
        check(not wrong, f"md5 of every image matches the manifest ({len(wrong)} differ)")

    pdr = load("plantdoc.csv")
    ev = load("plantdoc_eval.csv")
    print("== PlantDoc manifests ==")
    check(len(ev) == stats["plantdoc"]["eval_images"], f"plantdoc_eval.csv has {len(ev)} rows = stats.json")
    check(all(r["use_for_eval"] == "True" and r["shared"] == "True" for r in ev), "eval rows are shared-class and use_for_eval")
    check(all(classes[int(r["mapped_class_idx"])] == r["mapped_class"] for r in ev), "PlantDoc mapped_class_idx matches class order")
    seen = collections.defaultdict(int)
    for r in ev:
        if r["dup_group"]:
            seen[r["dup_group"]] += 1
    check(all(v == 1 for v in seen.values()), "at most one copy of each PlantDoc duplicate set is evaluated")
    conf = collections.defaultdict(set)
    for r in pdr:
        if r["dup_group"]:
            conf[r["dup_group"]].add(r["mapped_class"])
    check(not any(len(conf[r["dup_group"]]) > 1 for r in ev if r["dup_group"]), "no evaluated image has a copy under another label")
    md5s = [r["md5"] for r in ev]
    check(len(set(md5s)) == len(md5s), "no md5 repeated in plantdoc_eval.csv")
    if a.plantdoc_dir:
        pd = Path(a.plantdoc_dir)
        miss = [r["path"] for r in pdr if not (pd / r["path"]).is_file()]
        check(not miss, f"every PlantDoc path exists under {pd} ({len(miss)} missing)")
        if a.hash:
            wrong = [r["path"] for r in pdr if hashlib.md5((pd / r["path"]).read_bytes()).hexdigest() != r["md5"]]
            check(not wrong, f"md5 of every PlantDoc image matches ({len(wrong)} differ)")
    else:
        print("SKIP  PlantDoc files on disk (pass --plantdoc-dir)")

    print()
    print("ALL CHECKS PASSED" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
