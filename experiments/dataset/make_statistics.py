#!/usr/bin/env python3
"""Dataset statistics from the frozen manifests (no images needed, same result on every machine).

    python experiments/dataset/make_statistics.py

Writes DATASET_STATISTICS.md, statistics/*.csv and statistics/class_distribution.png.
"""
import collections, csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "statistics"
SPLITS = ("train", "val", "test")
# validated categorical slots 1-3 (light surface), see the dataviz palette
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}


def load(name):
    with open(HERE / "manifests" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def chart(per_class, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: chart skipped")
        return False
    rows = sorted(per_class, key=lambda r: r["usable"])
    fig, ax = plt.subplots(figsize=(10, 9), dpi=150)
    y = range(len(rows))
    left = [0] * len(rows)
    for s in SPLITS:
        vals = [r[s] for r in rows]
        ax.barh(y, vals, left=left, height=0.62, color=COLORS[s], label=s.capitalize(),
                edgecolor="white", linewidth=1.5)
        left = [l + v for l, v in zip(left, vals)]
    for i, r in enumerate(rows):
        ax.text(left[i] + 25, i, f"{r['usable']:,}", va="center", fontsize=8, color="#191919")
    ax.set_yticks(list(y), [r["class"] for r in rows], fontsize=8, color="#191919")
    ax.set_xlabel("Images", color="#666666")
    ax.set_xlim(0, max(left) * 1.1)
    ax.tick_params(axis="x", colors="#666666", labelsize=8)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=3)
    ax.set_title("PlantVillage images per class and split (34,954 usable, 70/15/15 by leaf group)",
                 fontsize=10, color="#191919", loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white", metadata={"Software": None})  # no version string: same bytes across installs
    plt.close(fig)
    return True


def main():
    OUT.mkdir(exist_ok=True)
    stats = json.load(open(HERE / "stats.json"))
    classes = json.load(open(HERE / "class_mapping.json", encoding="utf-8"))["classes"]
    allr = load("all.csv")
    orig = {s: load(f"{s}_original.csv") for s in ("val", "test")}
    removed = load("removed_files.csv")
    pdr = load("plantdoc.csv")
    total = len(allr)

    per_class = []
    for i, c in enumerate(classes):
        rs = [r for r in allr if r["class"] == c]
        row = {"class_idx": i, "class": c, "raw_files": stats["per_class"][c]["raw"], "usable": len(rs),
               **{s: sum(r["split"] == s for r in rs) for s in SPLITS},
               "val_original": sum(r["class"] == c for r in orig["val"]),
               "test_original": sum(r["class"] == c for r in orig["test"]),
               "augmented_copies": sum(r["is_augmented"] == "1" for r in rs),
               "leaf_groups": len({r["group_id"] for r in rs}),
               "share_of_dataset_pct": round(100 * len(rs) / total, 2),
               "plantdoc_eval": sum(r["mapped_class"] == c for r in pdr if r["use_for_eval"] == "True")}
        per_class.append(row)
    write_csv(OUT / "per_class.csv", per_class, list(per_class[0]))

    per_split = []
    for s in SPLITS:
        rs = [r for r in allr if r["split"] == s]
        per_split.append({"split": s, "images": len(rs), "share_pct": round(100 * len(rs) / total, 2),
                          "original": sum(r["is_augmented"] == "0" for r in rs),
                          "augmented_copies": sum(r["is_augmented"] == "1" for r in rs),
                          "leaf_groups": len({r["group_id"] for r in rs}),
                          "classes": len({r["class"] for r in rs})})
    write_csv(OUT / "per_split.csv", per_split, list(per_split[0]))

    excl = [{"dataset": "PlantVillage", "path": r["path"], "class": r["class"], "reason": r["reason"], "detail": r["detail"]}
            for r in removed]
    for r in pdr:
        if r["eval_status"] != "ok":
            detail = {"not_shared": f"PlantDoc-only class '{r['plantdoc_class']}'",
                      "duplicate_dropped": f"another copy of {r['dup_group']} is kept",
                      "label_conflict": f"copies of {r['dup_group']} carry different labels",
                      "corrupt": "unreadable"}[r["eval_status"]]
            excl.append({"dataset": "PlantDoc", "path": r["path"], "class": r["plantdoc_class"],
                         "reason": r["eval_status"], "detail": detail})
    write_csv(OUT / "exclusions.csv", excl, ["dataset", "path", "class", "reason", "detail"])
    has_chart = chart(per_class, OUT / "class_distribution.png")

    counts = [r["usable"] for r in per_class]
    ex = collections.Counter((e["dataset"], e["reason"]) for e in excl)
    sm = next(r for r in per_class if r["class"].startswith("Tomato_Spider"))
    L = []
    A = L.append
    A("# Dataset statistics\n")
    A("Generated by `make_statistics.py` from the frozen manifests (see `SPLITS_LOCK.json`). CSV versions: `statistics/`.\n")
    A("## Totals\n")
    A("| | Images |\n|---|---:|")
    A(f"| Files in the 23 class folders of `plant_doctor/Dataset/` | {stats['files_scanned_top_level']:,} |")
    A(f"| Excluded (1 non-image file, {stats['exact_duplicates_removed']} exact duplicates) | {len(removed)} |")
    A(f"| **Usable PlantVillage images** | **{total:,}** |")
    A(f"| of which original photos / pre-augmented copies | {total - stats['augmented_images']:,} / {stats['augmented_images']:,} |")
    A(f"| Leaf groups (unit of the split) | {stats['leaf_groups']:,} |")
    A(f"| PlantDoc images (both folders) / used for external evaluation | {len(pdr):,} / {stats['plantdoc']['eval_images']:,} |\n")
    A("## Per split\n")
    A("| Split | Images | Share | Original | Pre-augmented | Leaf groups | Classes |\n|---|---:|---:|---:|---:|---:|---:|")
    for r in per_split:
        A(f"| {r['split']} | {r['images']:,} | {r['share_pct']}% | {r['original']:,} | {r['augmented_copies']:,} | {r['leaf_groups']:,} | {r['classes']} |")
    A(f"| val_original / test_original | {len(orig['val']):,} / {len(orig['test']):,} | | | | | 23 |\n")
    A("## Per class\n")
    A("`PD eval` = images of this class in `plantdoc_eval.csv`.\n")
    A("| # | Class | Usable | Share | Train | Val | Test | Val orig | Test orig | Pre-aug. | Leaf groups | PD eval |")
    A("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in per_class:
        A(f"| {r['class_idx']} | {r['class']} | {r['usable']:,} | {r['share_of_dataset_pct']}% | {r['train']:,} | {r['val']} | {r['test']} | "
          f"{r['val_original']} | {r['test_original']} | {r['augmented_copies']:,} | {r['leaf_groups']:,} | {r['plantdoc_eval']} |")
    A("")
    A("## Class distribution\n")
    if has_chart:
        A("![Images per class and split](statistics/class_distribution.png)\n")
    big = max(per_class, key=lambda r: r["usable"])
    small = min(per_class, key=lambda r: r["usable"])
    A(f"- Largest class: {big['class']} ({big['usable']:,}); smallest: {small['class']} ({small['usable']}). Ratio {max(counts) / min(counts):.1f}x.")
    A(f"- Median class size {sorted(counts)[len(counts) // 2]:,}; {sum(c < 500 for c in counts)} classes have fewer than 500 images.")
    A("- Every split holds every class in the same 70/15/15 proportion (by image count, whole leaf groups).")
    A("- Pre-augmented copies exist only in the 4 Apple and 4 Corn classes; that is why their `orig` columns are lower than Val/Test.")
    A("- Report macro-F1 (primary) and per-class scores: accuracy is dominated by the large Tomato classes.\n")
    A("## Duplicates and exclusions\n")
    A("Every excluded file is listed with its reason in `statistics/exclusions.csv`.\n")
    A("| Dataset | Reason | Images |\n|---|---|---:|")
    names = {"corrupt_or_not_image": "not an image (SVN leftover)", "exact_duplicate": "exact duplicate (same md5), the other copy is kept",
             "not_shared": "class not in our 23 classes (see PLANTDOC_MAPPING.md)", "duplicate_dropped": "second copy of the same photo",
             "label_conflict": "same photo under two different labels (all copies dropped)", "corrupt": "unreadable"}
    for (d, r), n in sorted(ex.items()):
        A(f"| {d} | {names.get(r, r)} | {n} |")
    A(f"\nNot excluded, but kept together: the nested `plant_doctor/Dataset/Dataset/` folder is a byte-identical second copy of all "
      f"{stats['nested_copy'].get('files', 0):,} files and is never read; 8,926 pre-augmented copies and re-shots of one leaf stay in their leaf's split.\n")
    A(f"Spider mites: the class is mapped, but its {sm['plantdoc_eval']} PlantDoc images are multi-disease comparison panels "
      "(PLANTDOC_MAPPING.md). Report external results on the other 18 classes.\n")
    (HERE / "DATASET_STATISTICS.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote DATASET_STATISTICS.md and statistics/")


if __name__ == "__main__":
    sys.exit(main())
