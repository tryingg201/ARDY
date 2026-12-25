"""Command line interface:  python -m evaluation <command> [options]

Commands
    manifest     build a manifest CSV from an ImageFolder directory
    check-split  leakage audit of a train/val/test manifest (groups, identical files)
    predict      run a PyTorch or Keras checkpoint over a manifest -> predictions CSV
    evaluate     metrics, per-class table, confusion matrix for one predictions file
    compare      comparison table + significance tests for several predictions files
    gap          PlantVillage vs PlantDoc gap on the shared classes (19, 18 and 15-class variants)
    consistency  prediction stability under background replacement
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .io import Predictions, manifest_from_folder, read_manifest

HEADLINE = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy"]


def _dump(obj, path: Path) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=2, default=conv))


def _groups(pred: Predictions):
    if pred.extra is not None and "group_id" in pred.extra.columns:
        return pred.extra["group_id"].astype(str).to_numpy()
    return None


# --------------------------------------------------------------------------
def cmd_manifest(a):
    df = manifest_from_folder(a.root, split=a.split, domain=a.domain, skip_dirs=tuple(a.skip_dir))
    if a.merge_duplicates:
        import hashlib
        df["md5"] = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in df["filepath"]]
        # union-find over (group_id, md5) so identical files with different names share one group
        parent = {}
        def find(x):
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for g, h in zip(df["group_id"], df["md5"]):
            parent[find("g:" + g)] = find("h:" + h)
        roots = {}
        df["group_id"] = [roots.setdefault(find("g:" + g), g) for g in df["group_id"]]
        print(f"merged identical files: {df['group_id'].nunique()} groups after merging")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    counts = df["label"].value_counts().sort_index()
    print(f"{len(df)} images, {len(counts)} classes -> {a.out}")
    print(counts.to_string())


def cmd_check_split(a):
    """Leakage audit of a split manifest (needs columns filepath, label, split)."""
    import hashlib
    from .io import source_group_id
    df = read_manifest(a.manifest, root=a.root, check_files=not a.no_hash)
    if "split" not in df.columns:
        raise SystemExit("manifest needs a 'split' column")
    if "group_id" not in df.columns:
        df["group_id"] = [source_group_id(f, l) for f, l in zip(df["filepath"], df["label"])]
    problems = {}
    g = df.groupby("group_id")["split"].nunique()
    problems["groups_in_several_splits"] = int((g > 1).sum())
    if not a.no_hash:
        df["md5"] = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in df["filepath"]]
        h = df.groupby("md5")["split"].nunique()
        problems["identical_files_in_several_splits"] = int((h > 1).sum())
        lab = df.groupby("md5")["label"].nunique()
        problems["identical_files_with_different_labels"] = int((lab > 1).sum())
    counts = df.pivot_table(index="label", columns="split", values="filepath", aggfunc="count", fill_value=0)
    problems["classes_missing_from_a_split"] = int((counts == 0).any(axis=1).sum())
    print(counts.to_string())
    print(json.dumps(problems, indent=2))
    leaky = g[g > 1].index[:10].tolist()
    if leaky:
        print("examples of leaking groups:", leaky)
    if any(problems.values()):
        raise SystemExit("LEAKAGE CHECK FAILED")
    print("Leakage check passed.")


def cmd_predict(a):
    from .predict import load_class_names, predict_manifest, predict_manifest_torch
    manifest = read_manifest(a.manifest, root=a.root, split=a.split)
    if a.limit:
        shuffled = manifest.sample(frac=1.0, random_state=a.seed)
        manifest = (shuffled[shuffled.groupby("label").cumcount() < a.limit]
                    .sort_values(["label", "filepath"]).reset_index(drop=True))
    framework = a.framework or ("torch" if a.model.endswith((".pt", ".pth")) else "keras")
    classes = load_class_names(a.class_names)
    if framework == "torch":
        if not a.arch:
            raise SystemExit("--arch is required for PyTorch checkpoints")
        pred = predict_manifest_torch(a.model, manifest, classes, a.arch, img_size=a.img_size,
                                      batch_size=a.batch_size, run_name=a.run_name, tta_flip=a.tta_flip)
    else:
        if not a.preprocessing:
            raise SystemExit("--preprocessing is required for Keras models")
        pred = predict_manifest(a.model, manifest, classes, a.preprocessing,
                                img_size=a.img_size, interpolation=a.interpolation,
                                batch_size=a.batch_size, run_name=a.run_name, tta_flip=a.tta_flip)
    pred.meta["manifest"] = str(a.manifest)
    pred.meta["split"] = a.split
    pred.save(a.out)
    print(f"Saved {len(pred.filepaths)} predictions -> {a.out} ({pred.meta['ms_per_image']} ms/image)")


def evaluate_one(pred: Predictions, out_dir: Path, n_boot: int, title: str | None = None) -> dict:
    from .plots import plot_confusion, plot_per_class_metric
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(pred.class_names)
    unknown = sorted(set(pred.y_true) - set(labels))
    if unknown:
        raise ValueError(f"True labels not among model classes: {unknown[:5]}. "
                         "For PlantDoc use the 'gap' command with the class mapping.")
    yt, yp = pred.y_true, pred.y_pred
    summary = M.summary_metrics(yt, yp, labels, pred.probs, labels)
    if n_boot:
        g = _groups(pred)
        for k in ("accuracy", "macro_f1"):
            summary[f"{k}_ci95"] = M.bootstrap_ci(yt, yp, labels, k, n_boot=n_boot, groups=g)
    summary["run"] = pred.name
    summary["meta"] = pred.meta
    per_class = M.per_class_report(yt, yp, labels)
    cm = M.confusion(yt, yp, labels)
    per_class.to_csv(out_dir / "per_class.csv", index=False)
    cm.to_csv(out_dir / "confusion_matrix.csv")
    M.top_confusions(cm, 15).to_csv(out_dir / "top_confusions.csv", index=False)
    plot_confusion(cm, out_dir / "confusion_matrix.png", title or f"{pred.name}: confusion matrix")
    plot_confusion(cm, out_dir / "confusion_matrix_counts.png", title or f"{pred.name}: confusion matrix",
                   normalize=False)
    plot_per_class_metric({pred.name: per_class}, out_dir / "per_class_f1.png", "f1",
                          f"{pred.name}: per-class F1")
    _dump(summary, out_dir / "metrics.json")
    flagged = per_class[per_class["flag"] != ""]
    if len(flagged):
        print("Flagged classes:\n" + flagged[["class", "support", "n_predicted", "flag"]].to_string(index=False))
    return summary


def cmd_evaluate(a):
    pred = Predictions.load(a.pred)
    if a.name:
        pred.meta["run_name"] = a.name
    s = evaluate_one(pred, Path(a.out_dir), a.bootstrap)
    print(json.dumps({k: s[k] for k in HEADLINE + ["n_images"]}, indent=2))


def cmd_compare(a):
    from .plots import plot_per_class_metric
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    preds = [Predictions.load(p) for p in a.pred]
    names = a.names or [p.name for p in preds]
    if len(names) != len(preds):
        raise SystemExit("--names must match the number of --pred files")
    ref = preds[0]
    for n, p in zip(names, preds):
        p.meta["run_name"] = n
        if p.filepaths != ref.filepaths or list(p.y_true) != list(ref.y_true):
            raise SystemExit(f"'{n}' was not evaluated on the same images in the same order as '{names[0]}'. "
                             "Paired comparison requires identical evaluation sets.")
        if p.class_names != ref.class_names:
            raise SystemExit(f"'{n}' uses a different class order")
    labels = ref.class_names
    rows, tables = [], {}
    for n, p in zip(names, preds):
        s = M.summary_metrics(p.y_true, p.y_pred, labels, p.probs, labels)
        lo, hi = M.bootstrap_ci(p.y_true, p.y_pred, labels, "macro_f1", n_boot=a.bootstrap,
                                groups=_groups(p)) if a.bootstrap else (np.nan, np.nan)
        rows.append({"run": n, **{k: s[k] for k in HEADLINE}, "macro_f1_ci_low": lo,
                     "macro_f1_ci_high": hi, "ece": s.get("ece"),
                     "ms_per_image": p.meta.get("ms_per_image"),
                     "model_sha256": (p.meta.get("model_sha256") or "")[:12]})
        tables[n] = M.per_class_report(p.y_true, p.y_pred, labels)
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison.csv", index=False)
    tests = []
    for n, p in zip(names[1:], preds[1:]):
        mc = M.mcnemar_test(ref.y_true, ref.y_pred, p.y_pred)
        pb = M.paired_bootstrap_delta(ref.y_true, ref.y_pred, p.y_pred, labels,
                                      n_boot=a.bootstrap or 1000, groups=_groups(ref))
        tests.append({"reference": names[0], "candidate": n, "delta_macro_f1": pb["delta"],
                      "delta_ci_low": pb["ci_low"], "delta_ci_high": pb["ci_high"],
                      "mcnemar_p": mc["p_value"], "ref_right_cand_wrong": mc["a_right_b_wrong"],
                      "ref_wrong_cand_right": mc["a_wrong_b_right"]})
    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(out / "significance.csv", index=False)
    per_class = pd.concat({n: t.set_index("class")[["f1", "recall"]] for n, t in tables.items()}, axis=1)
    per_class.to_csv(out / "per_class_f1_recall.csv")
    plot_per_class_metric(tables, out / "per_class_f1.png", "f1", "Per-class F1 by model")
    md = ["| Run | Accuracy | Macro P | Macro R | Macro F1 (95% CI) | Balanced acc |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        ci = "" if np.isnan(r["macro_f1_ci_low"]) else f" ({r['macro_f1_ci_low']:.3f}-{r['macro_f1_ci_high']:.3f})"
        md.append(f"| {r['run']} | {r['accuracy']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} "
                  f"| {r['macro_f1']:.4f}{ci} | {r['balanced_accuracy']:.4f} |")
    if tests:
        md += ["", f"Paired tests against `{names[0]}` (same images):", "",
               "| Candidate | Delta macro F1 (95% CI) | McNemar p |", "|---|---|---|"]
        for t in tests:
            md.append(f"| {t['candidate']} | {t['delta_macro_f1']:+.4f} ({t['delta_ci_low']:+.4f} to "
                      f"{t['delta_ci_high']:+.4f}) | {t['mcnemar_p']:.3g} |")
    (out / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def cmd_gap(a):
    from .domain import GAP_VARIANTS, domain_gap, load_mapping
    from .plots import plot_confusion, plot_domain_gap
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    internal, external = Predictions.load(a.internal), Predictions.load(a.external)
    variants = {k: v for k, v in GAP_VARIANTS.items() if not a.only_all or k == "shared_19"}
    report = {}
    for vname, (healthy, low) in variants.items():
        mapping = load_mapping(a.mapping, include_assumed_healthy=healthy, include_low_support=low)
        res = domain_gap(internal, external, mapping)
        vdir = out / vname; vdir.mkdir(exist_ok=True)
        for prot, r in res["protocols"].items():
            yt_pv, yp_pv, yt_pd, yp_pd = r.pop("_y")
            pc = pd.DataFrame(r["per_class"])
            pc.to_csv(vdir / f"per_class_{prot}.csv", index=False)
            plot_domain_gap(pc, vdir / f"domain_gap_{prot}.png",
                            f"{internal.name}: controlled vs real-world F1 ({prot} protocol)")
            labels = res["shared_classes"]
            cm = M.confusion(yt_pd, yp_pd, labels if prot == "restricted" else
                             labels + sorted(set(yp_pd) - set(labels)))
            if prot == "full":
                cm = cm.loc[labels]  # rows: shared true classes; columns include outside predictions
            cm.to_csv(vdir / f"plantdoc_confusion_{prot}.csv")
            if prot == "restricted":
                plot_confusion(cm, vdir / "plantdoc_confusion_restricted.png",
                               f"{internal.name} on PlantDoc (shared classes)")
        report[vname] = res
        _dump(res, vdir / "gap.json")
    lines = ["| Variant | Protocol | Metric | PlantVillage | PlantDoc | Gap (abs) | Gap (rel) |",
             "|---|---|---|---|---|---|---|"]
    for vname, res in report.items():
        for prot, r in res["protocols"].items():
            for k in ("accuracy", "macro_f1"):
                g = r["gap"][k]
                lines.append(f"| {vname} ({len(res['shared_classes'])} cls) | {prot} | {k} | {g['internal']:.4f} | "
                             f"{g['external']:.4f} | {g['gap_abs']:+.4f} | {g['gap_rel']:+.1%} |")
    any_res = next(iter(report.values()))
    lines += ["", f"PlantDoc images predicted as a non-shared class (full protocol): "
                  f"{any_res.get('external_predicted_outside_shared', 0):.1%}"]
    (out / "gap.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_consistency(a):
    from .consistency import background_consistency
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    orig, var = Predictions.load(a.original), Predictions.load(a.variant)
    summary, per_class = background_consistency(orig, var, key=a.key)
    summary["run"] = orig.name
    per_class.to_csv(out / "background_per_class.csv", index=False)
    _dump(summary, out / "background_consistency.json")
    print(json.dumps(summary, indent=2))


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("manifest", help="build manifest from ImageFolder")
    p.add_argument("--root", required=True); p.add_argument("--out", required=True)
    p.add_argument("--split"); p.add_argument("--domain")
    p.add_argument("--skip-dir", action="append", default=[], help="class folder names to ignore (repeatable)")
    p.add_argument("--merge-duplicates", action="store_true",
                   help="hash files and put byte-identical files in the same group_id")
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("check-split", help="leakage audit of a train/val/test manifest")
    p.add_argument("--manifest", required=True); p.add_argument("--root")
    p.add_argument("--no-hash", action="store_true", help="skip file hashing (group check only)")
    p.set_defaults(func=cmd_check_split)

    p = sub.add_parser("predict", help="run a checkpoint over a manifest")
    p.add_argument("--model", required=True); p.add_argument("--manifest", required=True)
    p.add_argument("--class-names", required=True,
                   help="JSON list, a JSON object with 'classes'/'class_names' (experiments/dataset/class_mapping.json, "
                        "treatments.json) or .txt, in model output order")
    p.add_argument("--framework", choices=["torch", "keras"],
                   help="default: torch for .pt/.pth, keras otherwise")
    p.add_argument("--arch", choices=["efficientnet_b0", "mobilenet_v2"], help="PyTorch architecture")
    p.add_argument("--preprocessing", choices=["legacy_rescale", "mobilenet_v2", "efficientnet", "none"],
                   help="Keras models only (PyTorch preprocessing follows --arch)")
    p.add_argument("--out", required=True); p.add_argument("--root"); p.add_argument("--split")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--interpolation", default="bilinear", choices=["nearest", "bilinear", "bicubic"])
    p.add_argument("--batch-size", type=int, default=32); p.add_argument("--run-name")
    p.add_argument("--tta-flip", action="store_true", help="average with horizontal flip (report separately)")
    p.add_argument("--limit", type=int, help="max images per class (smoke tests only)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("evaluate", help="metrics for one predictions file")
    p.add_argument("--pred", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--name"); p.add_argument("--bootstrap", type=int, default=1000)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("compare", help="compare several predictions files on the same images")
    p.add_argument("--pred", nargs="+", required=True, help="first file is the reference")
    p.add_argument("--names", nargs="+"); p.add_argument("--out-dir", required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("gap", help="PlantVillage vs PlantDoc on shared classes")
    p.add_argument("--internal", required=True, help="predictions on the PlantVillage TEST split")
    p.add_argument("--external", required=True, help="predictions on PlantDoc (PlantDoc label names)")
    p.add_argument("--mapping", default=str(Path(__file__).parent / "configs" / "plantdoc_class_mapping.json"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--only-all", action="store_true", help="only the 19-class variant")
    p.set_defaults(func=cmd_gap)

    p = sub.add_parser("consistency", help="stability under background replacement")
    p.add_argument("--original", required=True); p.add_argument("--variant", required=True)
    p.add_argument("--key", default="image_id"); p.add_argument("--out-dir", required=True)
    p.set_defaults(func=cmd_consistency)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
