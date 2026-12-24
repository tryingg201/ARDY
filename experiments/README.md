# Experiments

Record each run's Git commit, dataset split identifier, model, preprocessing, seed, hyperparameters, training history, validation metrics, test metrics, and checkpoint location here. Only report measured results; do not tune on the held-out test set.

Log every run, including failed ones, in `run_registry.csv`. Produce metrics only with `python -m evaluation` (see `evaluation/README.md`) and keep the generated `runs/` and `reports/` folders out of Git, except for final summary tables.
