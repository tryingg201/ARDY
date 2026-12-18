# Crop Disease Detection — Deep Learning Course Project

This branch isolates the existing Plant Doctor module from ARDY for the course project (DL-2). The original ARDY main branch remains unchanged. Legacy source, dataset folders, saved model and treatments are retained under `plant_doctor/`; their provenance is the original ARDY repository and its commit history.

## Research objective

Test whether class-adaptive background consistency learning (ABCL) improves lightweight crop-disease image classification under background changes. ABCL is a proposed method, not a validated result or a claim of worldwide novelty.

## Project status

- Existing baseline: MobileNetV2 training script, saved H5 model, FastAPI and Streamlit component.
- Planned comparison: EfficientNetB0.
- Planned contribution: class-specific background-sensitivity weighted consistency loss.
- Dataset provenance, duplicate folders, image counts, class mapping, model metadata, and reproducibility must be validated before training. Prior model accuracy is not verified.
- The existing frontend component requires a standalone entry point or integration work; the legacy API also expects Redis. The application has not been run on this branch.

## Getting started

Clone the dedicated branch:

```bash
git clone --single-branch --branch deep-learning https://github.com/tryingg201/ARDY.git
cd ARDY
```

For training, use Google Colab with a GPU. Local development and CPU inference on Windows are supported goals, not yet tested. Do not run the legacy training script for final experiments before the dataset audit and corrected evaluation pipeline are merged.

## Structure

- `plant_doctor/`: existing source code, original dataset, legacy trained model, UI and API.
- `research/`: literature review and experimental planning.
- `experiments/`: run definitions, evaluation outputs and reproducibility notes as they are implemented.
- `TEAM_WORKFLOW.md`: branch ownership and review rules.

See [team workflow](TEAM_WORKFLOW.md) and [research plan](research/README.md).

Do not publish credentials, private data, or unlicensed images; confirm dataset reuse terms before final distribution. Do not merge the course branch into the original ARDY main branch.
