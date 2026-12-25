"""Reusable evaluation pipeline for the Crop Disease Detection (DL-2) project.

The pipeline is split in two stages so it does not depend on how a model was
trained:

1. ``predict``  - run a PyTorch or Keras checkpoint over a manifest and save a
   predictions file (one row per image, one probability column per class).
2. ``evaluate`` / ``compare`` / ``gap`` / ``consistency`` - compute metrics
   from predictions files only. Any training code can produce a
   predictions file in the same format and reuse every metric unchanged.

See evaluation/README.md for the file formats and commands.
"""

__version__ = "0.1.0"
