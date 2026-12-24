import csv
import json
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CAMPAIGN = ROOT / "runs/background_robustness/campaign_v1"
EVALUATION = CAMPAIGN / "evaluation"
DEPLOYMENT = ROOT / "runs/UI_Deployment"
OUTPUT = DEPLOYMENT / "background_challenge"

DATASET = ROOT / "plant_doctor/Dataset"
COMMIT = "24f9065ba0e4323fd3611ae6bee306bdcfee536a"

BACKGROUNDS = ["original", "soil", "vegetation", "neutral"]

MODELS = {
    "efficientnet_b0": ("original_efficientnet", 2),
    "mobilenet_v2": ("original_mobilenet", 0),
    "abcl_adaptive": ("adaptive", 1)
}


def load_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    assert not OUTPUT.exists(), "Output already exists"

    metadata = json.loads(
        (DEPLOYMENT / "models_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    mapping = subprocess.check_output(
        [
            "git", "show",
            f"{COMMIT}:experiments/dataset/class_mapping.json"
        ],
        cwd=ROOT
    ).decode("utf-8-sig")

    classes = json.loads(mapping)["classes"]

    pairs = load_csv(CAMPAIGN / "pair_manifest.csv")

    results = pd.read_csv(
        EVALUATION / "individual_results.csv"
    )

    summary = pd.read_csv(
        EVALUATION / "summary.csv"
    )

    generation = json.loads(
        (CAMPAIGN / "generation_summary.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(classes) == 23
    assert len(pairs) == 414
    assert len(results) == 96
    assert len(summary) == 8

    samples = {}

    for row in pairs:
        key = row["image_id"]

        if key not in samples:
            samples[key] = {
                "id": key,
                "class": row["class"],
                "class_idx": int(row["class_idx"]),
                "group_id": row["group_id"],
                "paths": {
                    "original": DATASET / row["original_path"]
                },
                "predictions": {}
            }

        sample = samples[key]

        assert row["background"] not in sample["paths"]

        sample["paths"][row["background"]] = (
            CAMPAIGN / row["modified_path"]
        )

    assert len(samples) == 138

    for sample in samples.values():
        assert set(sample["paths"]) == set(BACKGROUNDS)

        assert all(
            path.is_file()
            for path in sample["paths"].values()
        )

        assert classes[sample["class_idx"]] == sample["class"]

    for model_id, (method, seed) in MODELS.items():

        info = metadata[model_id]

        actual_hash = hashlib.sha256(
            (DEPLOYMENT / info["filename"]).read_bytes()
        ).hexdigest()

        assert actual_hash == info["sha256"]

        run = results[
            (results["method"] == method) &
            (results["seed"] == seed) &
            (results["background"] == "all")
        ]

        assert len(run) == 1

        assert (
            run.iloc[0]["checkpoint_sha256"]
            == actual_hash
        ), f"Checkpoint mismatch: {model_id}"

        with np.load(
            EVALUATION / f"{method}_seed{seed}_probabilities.npz",
            allow_pickle=False
        ) as data:

            ids = data["image_ids"].tolist()
            labels = data["labels"]

            assert len(ids) == 138
            assert len(set(ids)) == 138
            assert set(ids) == set(samples)

            for kind in BACKGROUNDS:
                assert data[kind].shape == (138, 23)
                assert np.isfinite(data[kind]).all()
                assert np.allclose(
                    data[kind].sum(axis=1), 1, atol=1e-5
                )

            for i, key in enumerate(ids):
                sample = samples[key]

                assert sample["class_idx"] == int(labels[i])

                predictions = {}

                for kind in BACKGROUNDS:
                    p = data[kind][i]
                    index = int(p.argmax())

                    predictions[kind] = {
                        "class_idx": index,
                        "disease": classes[index],
                        "confidence": float(p[index]),
                        "true_probability": float(p[labels[i]]),
                        "correct": index == int(labels[i])
                    }

                sample["predictions"][model_id] = predictions

        print("PASS: Verified deployment predictions:", model_id)

    images = OUTPUT / "images"
    images.mkdir(parents=True, exist_ok=False)

    wins = 0
    failures = 0

    for key, sample in samples.items():

        sample["images"] = {}

        for kind, source in sample.pop("paths").items():

            filename = f"{key}_{kind}{source.suffix.lower()}"

            shutil.copy2(source, images / filename)

            sample["images"][kind] = filename

        predictions = sample["predictions"]

        win_backgrounds = []
        failure_backgrounds = []

        for kind in BACKGROUNDS[1:]:

            adaptive = predictions["abcl_adaptive"][kind]
            efficient = predictions["efficientnet_b0"][kind]
            mobile = predictions["mobilenet_v2"][kind]

            if (
                adaptive["correct"] and
                predictions["abcl_adaptive"]["original"]["correct"] and
                (
                    (
                        predictions["efficientnet_b0"]["original"]["correct"]
                        and not efficient["correct"]
                    )
                    or
                    (
                        predictions["mobilenet_v2"]["original"]["correct"]
                        and not mobile["correct"]
                    )
                )
            ):
                win_backgrounds.append(kind)

            if not adaptive["correct"]:
                failure_backgrounds.append(kind)

        sample["win_backgrounds"] = win_backgrounds
        sample["failure_backgrounds"] = failure_backgrounds

        wins += bool(win_backgrounds)
        failures += bool(failure_backgrounds)

    payload = {
        "schema_version": 1,
        "dataset_commit": COMMIT,
        "backgrounds": BACKGROUNDS,
        "classes": classes,
        "deployment_models": {
            key: {
                "method": method,
                "seed": seed,
                "source_run": metadata[key]["source_run"],
                "sha256": metadata[key]["sha256"]
            }
            for key, (method, seed) in MODELS.items()
        },
        "generation": generation,
        "research_summary": summary.to_dict(orient="records"),
        "samples": list(samples.values()),
        "case_counts": {
            "adaptive_retention_wins": wins,
            "adaptive_failures": failures
        },
        "notes": [
            "Predictions are precomputed on held-out images.",
            "Interactive cases use validation-selected checkpoints.",
            "Research summary averages three seeds.",
            "Synthetic backgrounds do not represent all field conditions.",
            "Only quality-gate accepted images are included.",
            "Win and failure categories may overlap."
        ]
    }

    (OUTPUT / "challenge.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    assert len(list(images.iterdir())) == 552

    print("\nVERIFIED IMAGES: 552")
    print("VERIFIED ORIGINAL SAMPLES: 138")
    print("VERIFIED DEPLOYMENT MODELS: 3/3")
    print("Adaptive retention win cases:", wins)
    print("Adaptive failure cases:", failures)
    print("BACKGROUND CHALLENGE EXPORT COMPLETE")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
