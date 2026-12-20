# ABCL - Adaptive Background Consistency Learning

## Objective
Evaluate class-adaptive background consistency learning
for crop disease classification.

## Environment
- Python 3.13
- PyTorch 2.7.1 (CUDA 11.8)
- Torchvision 0.22.1
- OpenCV
- NVIDIA RTX 3050 Laptop GPU

## Dataset
- Dataset commit: 24f9065ba0e4323fd3611ae6bee306bdcfee536a
- PlantVillage: 23 classes
- PlantVillage original test: 3887 images
- PlantDoc external evaluation: 1644 images, 19 shared classes

## Implemented Components
- Hybrid foreground segmentation
- Quality-gated background perturbation
- Deterministic training pair cache
- Jensen-Shannon consistency loss
- Class-adaptive sensitivity weighting
- Controlled fine-tuning runner
- Validation and final evaluation pipelines
- PyTorch API integration

## Pair Cache
- Total selected training samples: 2288
- Accepted pairs: 1470
- Rejected pairs: 818

Rejected pairs retain original-image classification training.

## Installation

python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118

python -m pip install -r experiments/abcl/requirements.txt

## Verification
- Loss unit checks: passed
- MobileNetV2 integration smoke test: passed
- Paired dataset checks: passed
- Experiment runner smoke test: passed
- Final evaluation manifest validation: passed
- UI/API connection: verified without a trained model

## Pending
- Receive trained baseline checkpoints
- Verify preprocessing and class mapping compatibility
- Estimate real class background sensitivity
- Run controlled experiments
- Evaluate held-out datasets
- Integrate the selected trained model

## Limitations
Segmentation is imperfect, particularly for maize images.
Accepted images may retain shadows and background edges.
Pair generation rates are not segmentation accuracy.

No final performance improvement or research novelty
has been established yet.
