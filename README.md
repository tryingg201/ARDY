# 🌿 ARDY — Plant Doctor

**Adaptive Background Consistency Learning for Robust Crop Disease Classification Using Lightweight CNNs (ABCL)**

![Python](https://img.shields.io/badge/Python-PyTorch-39754D) ![FastAPI](https://img.shields.io/badge/API-FastAPI-39754D) ![Research](https://img.shields.io/badge/Research-Deep%20Learning-183D2B)

Egypt University of Informatics · Deep Learning Project · Fall 2026

## Overview

ARDY investigates whether lightweight crop disease classifiers can become less sensitive to image backgrounds. Our proposed **ABCL** method combines supervised classification with class-dependent prediction consistency between original and background-modified leaf images.

The project includes a FastAPI-powered botanical web interface for live disease prediction, model comparison, per-class research exploration, and an interactive background challenge.

## Key results

All values below are means across three training seeds.

| Model / training condition | PlantVillage macro-F1 | PlantDoc macro-F1 | Modified-background accuracy |
|---|---:|---:|---:|
| Original EfficientNet-B0 | 99.12% | 22.63% | 82.37% |
| Original MobileNetV2 | 97.88% | 19.68% | 78.34% |
| Original-only fine-tuning | 98.45% | 22.10% | 80.84% |
| Paired augmentation | 98.39% | 22.14% | 88.24% |
| Fixed consistency | 98.29% | 22.33% | 88.89% |
| Matched fixed consistency | 98.32% | 21.82% | 88.16% |
| **ABCL (adaptive)** | **97.97%** | **22.36%** | **90.82%** |
| Permuted sensitivity | 98.37% | 22.60% | 90.50% |

ABCL achieved **+8.45 percentage points** in modified-background accuracy relative to original EfficientNet-B0 and reduced its accuracy drop by **57.1%**. Prediction flip rate decreased from 17.23% to 8.29%, and normalized background sensitivity decreased from 0.1546 to 0.0667.

These are exploratory synthetic-background results. ABCL did not consistently improve PlantDoc performance, and its small advantage over the permuted control does not establish statistically reliable superiority of class-adaptive weighting.

## Methodology

See the [Final Research Methodology](research/methodology.md) for the complete experimental design, mathematical formulation, evaluation protocols, and limitations.

```mermaid
flowchart LR
    A[Original leaf] --> B[Hybrid segmentation]
    B --> C[Background replacement]
    C --> D{Quality gate}
    D -->|Accepted| E[Original and modified pair]
    D -->|Rejected| F[Original only]
    E --> G[Shared EfficientNet-B0]
    F --> G
    G --> H[Classification and adaptive consistency loss]
```

For original and modified predictions $p$ and $q$:

$$m=(p+q)/2$$

$$J(p,q)=\frac{KL(p\Vert m)+KL(q\Vert m)}{2\ln 2}$$

$$\lambda_c=\lambda_0(1+\alpha s_c)$$

$$L=\frac{1}{B}\sum_i[CE_i+a_i\lambda_{y_i}J(p_i,q_i)]$$

Here, $s_c$ is the class sensitivity estimated from accepted training pairs using the frozen baseline; $a_i$ indicates an accepted pair. For accepted pairs, classification loss averages original and modified cross-entropy; rejected pairs use original-only supervision. We use $\lambda_0=1$, $\alpha=2$, and default weight 1 for classes with fewer than ten accepted pairs. ABCL changes training, not the inference architecture.

## Data and experimental design

| Item | Count |
|---|---:|
| Crop-condition classes | 23 |
| PlantVillage training manifest records | 24,473 |
| Original-only validation images | 3,887 |
| Original-only test images | 3,887 |
| PlantDoc external evaluation images | 1,644 (19 shared classes) |
| ABCL selected training samples | 2,288 |
| Accepted / rejected training pairs | 1,470 / 818 |

PlantVillage uses frozen group-aware splits. PlantDoc is reserved for external evaluation. Inputs are RGB, resized to 224 × 224 with backbone-specific normalization.

Six original baseline runs (two backbones × three seeds) and eighteen controlled EfficientNet-B0 fine-tuning runs (six conditions × three seeds) produce 24 evaluated checkpoints. Controlled runs use AdamW, batch size 32, learning rate and weight decay 1e-4, five epochs, and best validation macro-F1 checkpoint selection. See [final training protocol](research/final_training_protocol.md).

The exploratory held-out challenge selected 230 original test images, accepted 138 across 20 classes, and generated 414 synthetic variants (soil-like, vegetation-like and neutral). All 24 checkpoints were evaluated on the accepted subset.

## Repository structure

```text
ARDY/
├── experiments/
│   ├── dataset/                  # Data manifests and external dataset preparation
│   ├── baselines/                # Baseline architectures and training
│   └── abcl/                     # Pair generation, losses, training and evaluation
├── plant_doctor/
│   ├── api_abcl.py               # FastAPI inference and research endpoints
│   ├── web_abcl.py               # Web application and challenge assets
│   └── garden/                   # Botanical web interface
├── research/                     # Research and experimental protocols
├── tests/                        # Evaluation tests
└── runs/                         # Local artifacts (not tracked in Git)
```

## Quick start — web application

### 1. Clone and prepare the environment

Windows PowerShell (from a directory where you want to clone the project):

```powershell
git clone --branch integration/final https://github.com/tryingg201/ARDY.git
cd ARDY
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r experiments/abcl/requirements.txt
python -m pip install fastapi uvicorn python-multipart pillow
```

The web application runs on CPU. For GPU training, install a PyTorch build compatible with your CUDA environment. The original local experiments used PyTorch 2.7.1+cu118; the controlled campaign ran on a Colab Tesla T4. These installation commands are a setup guide, not a fully locked environment specification.

### 2. Restore deployment artifacts

Download `ARDY_UI_Deployment_Final.zip` from the team's shared Google Drive folder (request access from the team if needed). Extract it into `runs/` so the resulting layout is:

```text
runs/UI_Deployment/
├── models_metadata.json
├── research_insights.json
├── *.pt
└── background_challenge/
    ├── challenge.json
    └── images/
```

Do not rename the checkpoint files. The API validates checkpoint hashes, class mapping and metadata. The deployment archive is separate from the Git repository.

### 3. Launch Plant Doctor

```powershell
python -m uvicorn plant_doctor.web_abcl:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/garden/** in your browser. API documentation: http://127.0.0.1:8000/docs.

Features include JPEG/PNG upload, individual or three-model inference, disease and confidence display, per-class research metrics, and precomputed background challenge examples. Confidence is a softmax score, not measured accuracy or a calibrated probability of correctness.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Model and service readiness |
| `GET /models` | Available models and metadata |
| `POST /predict` | Single-model prediction (multipart file and optional model) |
| `POST /compare` | Three-model prediction comparison |
| `GET /research` | Per-class experimental evidence |
| `GET /background-challenge` | Precomputed challenge evidence |

## Reproduce experiments

Run from the repository root with the environment activated. Training requires the original baseline checkpoints and the paired training cache; restore these from the team's training archive, `ARDY_Training_Data.zip`, preserving repository-relative paths. See [ABCL documentation](experiments/abcl/README.md) for cache preparation and training details.

```powershell
python experiments/abcl/run_experiment.py --help
python experiments/abcl/final_evaluation.py --help
python experiments/dataset/fetch_plantdoc.py --help
```

Example controlled adaptive run (seed 0):

```powershell
python experiments/abcl/run_experiment.py --backbone efficientnet_b0 --mode adaptive --checkpoint runs/baselines/Newest_Things/efficientnet_b0_seed0/best_model.pt --epochs 5 --batch-size 32 --lr 0.0001 --weight-decay 0.0001 --lambda-0 1 --alpha 2 --seed 0 --output-dir runs/ABCL_Results
```

Repeat with seeds 0, 1 and 2 and modes `baseline`, `augmentation`, `fixed`, `matched_fixed`, `adaptive`, and `permuted`, using the corresponding original checkpoint. Fetch the pinned PlantDoc dataset before full external evaluation; consult the evaluator's CLI help for checkpoint and output options. Original baseline checkpoints do not embed the dataset commit, so the evaluator uses the pinned evaluation dataset with an explicit warning.

### Verification

```powershell
python experiments/abcl/test_losses.py
python experiments/abcl/paired_dataset.py
python -m pytest tests/test_evaluation.py -q
python experiments/abcl/final_evaluation.py --check-only
```

The final local verification passed loss and cache tests, 13 evaluation unit tests, and manifest checks. The manifest-only command does not perform inference. For the background challenge, see `generate_robustness_pairs.py`, `background_robustness.py`, and `export_background_challenge.py` under `experiments/abcl/`.

## Limitations

- Synthetic backgrounds do not reproduce the full complexity of real farms, including occlusion, lighting and overlapping leaves.
- Quality-gate selection excludes difficult samples and leaves three classes without accepted challenge examples.
- Three training seeds limit statistical conclusions; the permuted control nearly matches adaptive consistency.
- External PlantDoc performance remains low; the system is a research prototype, not a validated agricultural diagnostic tool.
- Original baseline training provenance is less complete than that of the controlled ABCL runs.

## Team

| Member | Contribution |
|---|---|
| Yassin | ABCL development, integration, training campaign and web application |
| Fathy | Research methodology and evaluation |
| Mazen | Baseline architectures and training |
| Ali | Dataset preparation and preprocessing |

## Research artifacts

The final report, 13-slide presentation, original baseline artifacts, controlled training results, final evaluation evidence, and deployment archive are maintained in the shared Google Drive folder.

**Shared Drive folder:**  
[https://drive.google.com/drive/folders/1grHKkVKJErBiG0V5vtIJGftFsCeSPEpW](https://drive.google.com/drive/folders/1grHKkVKJErBiG0V5vtIJGftFsCEsPEpW)

Repository: [integration/final](https://github.com/tryingg201/ARDY/tree/integration/final) · Final code commit: `99342b9d5e69bd6b87bf69198b532d290aa334af` (before README update).

### Selected references

- Tan & Le (2019), [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946).
- Sandler et al. (2018), [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381).
- [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset).
- [PlantDoc dataset](https://github.com/pratikkayal/PlantDoc-Dataset).
- See the final research report for the complete five-paper literature review and bibliography.

## Final Submission & Research Artifacts

[Download the complete ARDY research and deployment package](https://drive.google.com/drive/folders/1grHKkVKJErBiG0V5vtIJGftFsCEsPEpW?usp=sharing)

The package includes:
- Research report and presentation.
- Training dataset.
- Baseline and ABCL experiment results.
- Final evaluation metrics.
- Background robustness evidence.
- Deployment-ready model checkpoints and UI assets.

