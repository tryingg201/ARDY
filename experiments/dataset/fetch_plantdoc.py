#!/usr/bin/env python3
"""Download PlantDoc at the exact commit our manifests were built from.

    python experiments/dataset/fetch_plantdoc.py                 # -> data/external/PlantDoc-Dataset
    python experiments/dataset/fetch_plantdoc.py --dest /content/PlantDoc-Dataset   # e.g. on Colab

Needs git. About 1 GB. `data/external/` is git-ignored, so nothing is committed.
"""
import argparse, subprocess, sys
from pathlib import Path

URL = "https://github.com/pratikkayal/PlantDoc-Dataset"
COMMIT = "5467f6012d78d1c446145d5f582da6096f852ae8"  # master on 2026-12-19, 2578 images


def run(*cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(root / "data" / "external" / "PlantDoc-Dataset"))
    dest = Path(ap.parse_args().dest)
    if (dest / ".git").is_dir():
        print(f"{dest} exists, checking out {COMMIT[:7]}")
        run("git", "-C", str(dest), "fetch", "--depth", "1", "origin", COMMIT)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--depth", "1", URL, str(dest))
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        run("git", "-C", str(dest), "fetch", "--depth", "1", "origin", COMMIT)
        run("git", "-C", str(dest), "checkout", "--detach", COMMIT)
    n = sum(1 for s in ("train", "test") for f in (dest / s).rglob("*") if f.is_file())
    print(f"PlantDoc at {COMMIT[:7]}: {n} images in {dest}")
    if n != 2578:
        print("WARNING: expected 2578 images", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
