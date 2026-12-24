import csv
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import f1_score

from paired_dataset import ROOT, DATASET, read_image
from run_experiment import build_model


CAMPAIGN = (
    ROOT / "runs" / "background_robustness" / "campaign_v1"
)

OUTPUT = CAMPAIGN / "evaluation"

MODES = [
    "baseline",
    "augmentation",
    "fixed",
    "matched_fixed",
    "adaptive",
    "permuted"
]

BACKGROUNDS = ["soil", "vegetation", "neutral"]

BATCH_SIZE = 16

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def discover_checkpoints():
    records = []

    baseline_root = ROOT / "runs" / "baselines" / "Newest_Things"

    for backbone, name in [
        ("efficientnet_b0", "original_efficientnet"),
        ("mobilenet_v2", "original_mobilenet")
    ]:
        for seed in range(3):
            path = (
                baseline_root /
                f"{backbone}_seed{seed}" /
                "best_model.pt"
            )

            assert path.is_file(), path

            records.append((name, backbone, seed, path))

    abcl_root = ROOT / "runs" / "ABCL_Results"

    for mode in MODES:
        for seed in range(3):
            matches = [
                p for p in abcl_root.rglob("best_model.pt")
                if p.parent.name.startswith(
                    f"efficientnet_b0_{mode}_seed{seed}_"
                )
            ]

            assert len(matches) == 1, (mode, seed, matches)

            records.append((
                mode, "efficientnet_b0", seed, matches[0]
            ))

    assert len(records) == 24

    return records


@torch.inference_mode()
def predict(model, images):
    batches = []

    for start in range(0, len(images), BATCH_SIZE):
        batch = images[start:start + BATCH_SIZE].to(DEVICE)

        logits = model(batch)

        assert torch.isfinite(logits).all()

        probs = logits.softmax(dim=1).cpu().numpy()

        batches.append(probs)

    return np.concatenate(batches)


def js_divergence(p, q):
    p = np.clip(p.astype(np.float64), 1e-12, 1)
    q = np.clip(q.astype(np.float64), 1e-12, 1)

    m = (p + q) / 2

    return 0.5 * (
        (p * np.log(p / m)).sum(axis=1) +
        (q * np.log(q / m)).sum(axis=1)
    )


def calculate_metrics(p, q, y):
    original_pred = p.argmax(axis=1)
    modified_pred = q.argmax(axis=1)

    correct_o = original_pred == y
    correct_m = modified_pred == y

    retained = correct_o & correct_m

    labels = sorted(set(y.tolist()))

    return {
        "pairs": len(y),
        "original_accuracy": float(correct_o.mean()),
        "modified_accuracy": float(correct_m.mean()),
        "accuracy_drop": float(
            correct_o.mean() - correct_m.mean()
        ),
        "original_f1": float(f1_score(
            y, original_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )),
        "modified_f1": float(f1_score(
            y, modified_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )),
        "flip_rate": float(
            (original_pred != modified_pred).mean()
        ),
        "mean_bss": float(
            js_divergence(p, q).mean() / np.log(2)
        ),
        "correct_retention": (
            float(retained.sum() / correct_o.sum())
            if correct_o.any() else None
        ),
        "true_probability_drop": float(
            (
                p[np.arange(len(y)), y] -
                q[np.arange(len(y)), y]
            ).mean()
        )
    }


def main():
    assert DEVICE.type == "cuda", "CUDA unavailable"

    print("Device:", torch.cuda.get_device_name(0))

    pairs = load_csv(CAMPAIGN / "pair_manifest.csv")
    quality = load_csv(CAMPAIGN / "quality_report.csv")

    accepted = [
        r for r in quality if r["accepted"] == "True"
    ]

    assert len(accepted) == 138
    assert len(pairs) == 414

    ids = [r["image_id"] for r in accepted]

    assert len(set(ids)) == len(ids)

    positions = {
        key: i for i, key in enumerate(ids)
    }

    labels = np.array([
        int(r["class_idx"]) for r in accepted
    ])

    classes = np.array([
        r["class"] for r in accepted
    ])

    assert len(set(classes)) == 20

    variant_paths = {}

    for row in pairs:
        key = (row["image_id"], row["background"])

        assert key not in variant_paths

        i = positions[row["image_id"]]

        assert int(row["class_idx"]) == labels[i]
        assert row["class"] == classes[i]
        assert row["original_path"] == accepted[i]["path"]

        variant_paths[key] = CAMPAIGN / row["modified_path"]

    checkpoints = discover_checkpoints()

    OUTPUT.mkdir(parents=True, exist_ok=False)

    overall = []
    per_class = []
    predictions = []

    for backbone in ["efficientnet_b0", "mobilenet_v2"]:

        print("\nPreparing tensors:", backbone)

        originals = torch.stack([
            read_image(DATASET / r["path"], backbone)
            for r in accepted
        ])

        variants = {
            kind: torch.stack([
                read_image(
                    variant_paths[(key, kind)], backbone
                )
                for key in ids
            ])
            for kind in BACKGROUNDS
        }

        for method, model_backbone, seed, path in checkpoints:

            if model_backbone != backbone:
                continue

            print(
                f"\nEvaluating {method} | seed={seed}",
                flush=True
            )

            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=True
            )

            config = checkpoint["config"]

            actual_backbone = config.get(
                "backbone", checkpoint.get("model_name")
            )

            assert actual_backbone == backbone

            actual_seed = config.get(
                "seed", checkpoint.get("seed")
            )

            assert int(actual_seed) == seed

            if method in MODES:
                assert config["mode"] == method

                assert config["dataset_commit"] == (
                    "24f9065ba0e4323fd3611ae6bee306bdcfee536a"
                )

            model = build_model(backbone)

            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True
            )

            model = model.to(DEVICE).eval()

            p = predict(model, originals)

            q_all = {
                kind: predict(model, variants[kind])
                for kind in BACKGROUNDS
            }

            identity = {
                "method": method,
                "backbone": backbone,
                "seed": seed,
                "checkpoint_sha256": hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            }

            run_name = f"{method}_seed{seed}"

            np.savez_compressed(
                OUTPUT / f"{run_name}_probabilities.npz",
                image_ids=np.array(ids),
                labels=labels,
                original=p,
                **q_all
            )

            comparisons = {
                kind: (p, q_all[kind], labels, classes)
                for kind in BACKGROUNDS
            }

            comparisons["all"] = (
                np.concatenate([p] * 3),
                np.concatenate([
                    q_all[k] for k in BACKGROUNDS
                ]),
                np.tile(labels, 3),
                np.tile(classes, 3)
            )

            for kind, (po, qm, y, names) in comparisons.items():

                metrics = calculate_metrics(po, qm, y)

                overall.append({
                    **identity,
                    "background": kind,
                    **metrics
                })

                for class_name in sorted(set(names)):
                    mask = names == class_name

                    per_class.append({
                        **identity,
                        "background": kind,
                        "class": class_name,
                        **calculate_metrics(
                            po[mask], qm[mask], y[mask]
                        )
                    })

                if kind == "all":
                    print(json.dumps(metrics, indent=2))

            for kind, q in q_all.items():

                bss = js_divergence(p, q) / np.log(2)

                for i, key in enumerate(ids):
                    predictions.append({
                        "method": method,
                        "seed": seed,
                        "image_id": key,
                        "class": classes[i],
                        "true_label": int(labels[i]),
                        "background": kind,
                        "original_prediction": int(p[i].argmax()),
                        "modified_prediction": int(q[i].argmax()),
                        "original_true_probability": float(
                            p[i, labels[i]]
                        ),
                        "modified_true_probability": float(
                            q[i, labels[i]]
                        ),
                        "bss": float(bss[i])
                    })

            pd.DataFrame(overall).to_csv(
                OUTPUT / "individual_results.csv",
                index=False
            )

            pd.DataFrame(per_class).to_csv(
                OUTPUT / "per_class_results.csv",
                index=False
            )

            pd.DataFrame(predictions).to_csv(
                OUTPUT / "pair_predictions.csv",
                index=False
            )

            del model, checkpoint

            torch.cuda.empty_cache()

            print("PASS:", run_name, flush=True)

        del originals, variants

    df = pd.DataFrame(overall)

    assert len(df) == 24 * 4
    assert len(per_class) == 24 * 4 * 20
    assert len(predictions) == 24 * 414

    combined = df[df["background"] == "all"]

    metrics = [
        "original_accuracy",
        "modified_accuracy",
        "accuracy_drop",
        "original_f1",
        "modified_f1",
        "flip_rate",
        "mean_bss",
        "correct_retention",
        "true_probability_drop"
    ]

    assert (combined.groupby("method").size() == 3).all()

    summary = combined.groupby("method")[metrics].agg(
        ["mean", "std"]
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary.to_csv(OUTPUT / "summary.csv")

    print("\nFINAL ROBUSTNESS RESULTS")

    display = combined.groupby("method")[[
        "original_accuracy",
        "modified_accuracy",
        "accuracy_drop",
        "flip_rate",
        "mean_bss",
        "correct_retention"
    ]].mean() * 100

    print(display.round(2).to_string())

    print("\nVERIFIED CHECKPOINTS: 24/24")
    print("VERIFIED PAIR PREDICTIONS:", len(predictions))
    print("ROBUSTNESS EVALUATION COMPLETE")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
