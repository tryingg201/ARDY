import os
import io
import json
import hashlib
import logging
import subprocess

from pathlib import Path
from contextlib import asynccontextmanager

import torch
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from torchvision import models, transforms

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent

DEPLOYMENT = Path(os.getenv(
    "ARDY_DEPLOYMENT_DIR",
    str(ROOT / "runs" / "UI_Deployment")
))

DATASET_COMMIT = "24f9065ba0e4323fd3611ae6bee306bdcfee536a"
MAX_FILE_SIZE = 5 * 1024 * 1024
DEVICE = torch.device("cpu")

MODEL_SPECS = {
    "efficientnet_b0": ("EfficientNetB0", "efficientnet_b0"),
    "mobilenet_v2": ("MobileNetV2", "mobilenet_v2"),
    "abcl_adaptive": ("ABCL Adaptive", "efficientnet_b0")
}

logger = logging.getLogger("ARDY")

state = {
    "models": {},
    "classes": [],
    "treatments": {},
    "metadata": {},
    "research": None
}


def build_model(backbone):
    if backbone == "mobilenet_v2":
        return models.mobilenet_v2(
            weights=None, num_classes=23
        )

    if backbone == "efficientnet_b0":
        return models.efficientnet_b0(
            weights=None, num_classes=23
        )

    raise ValueError(f"Unsupported backbone: {backbone}")


def preprocess(image, backbone):
    if backbone == "mobilenet_v2":
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
    else:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

    pipeline = transforms.Compose([
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BILINEAR
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    return pipeline(image).unsqueeze(0).to(DEVICE)


@asynccontextmanager
async def lifespan(app):
    try:
        metadata = json.loads(
            (DEPLOYMENT / "models_metadata.json")
            .read_text(encoding="utf-8")
        )

        research = json.loads(
            (DEPLOYMENT / "research_insights.json")
            .read_text(encoding="utf-8")
        )

        if research["dataset_commit"] != DATASET_COMMIT:
            raise ValueError("Research dataset mismatch")

        mapping = subprocess.check_output(
            [
                "git", "show",
                f"{DATASET_COMMIT}:experiments/dataset/class_mapping.json"
            ],
            cwd=ROOT
        ).decode("utf-8-sig")

        classes = json.loads(mapping)["classes"]

        treatment_data = json.loads(
            (BASE / "treatments.json").read_text(encoding="utf-8")
        )

        if len(classes) != 23:
            raise ValueError("Expected 23 classes")

        if classes != treatment_data["class_names"]:
            raise ValueError("Class mapping mismatch")

        loaded = {}

        for name, (label, backbone) in MODEL_SPECS.items():
            info = metadata[name]
            path = DEPLOYMENT / info["filename"]

            actual_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            if actual_hash != info["sha256"]:
                raise ValueError(f"Checkpoint hash mismatch: {name}")

            checkpoint = torch.load(
                path,
                map_location=DEVICE,
                weights_only=True
            )

            config = checkpoint["config"]

            actual_backbone = config.get(
                "backbone", checkpoint.get("model_name")
            )

            if actual_backbone != backbone:
                raise ValueError(f"Backbone mismatch: {name}")

            if name == "abcl_adaptive":
                if config.get("dataset_commit") != DATASET_COMMIT:
                    raise ValueError("ABCL dataset mismatch")

                if config.get("mode") != "adaptive":
                    raise ValueError("Expected adaptive checkpoint")

            if abs(float(checkpoint["best_val_f1"]) -
                   float(info["validation_f1"])) > 1e-8:
                raise ValueError(f"Validation metadata mismatch: {name}")

            model = build_model(backbone)

            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True
            )

            model.to(DEVICE)
            model.eval()

            with torch.inference_mode():
                output = model(torch.zeros(1, 3, 224, 224))

            if output.shape != (1, 23) or not torch.isfinite(output).all():
                raise ValueError(f"Invalid model output: {name}")

            loaded[name] = model

            print(f"READY: {label}")

            del checkpoint

        state.update({
            "models": loaded,
            "classes": classes,
            "treatments": treatment_data.get("treatments", {}),
            "metadata": metadata,
            "research": research
        })

        print("ALL THREE MODELS LOADED")

    except Exception:
        logger.exception("Deployment startup failed")
        state["models"] = {}

    yield

    state["models"].clear()


app = FastAPI(
    title="ARDY - Plant Doctor",
    lifespan=lifespan
)


def require_ready():
    if len(state["models"]) != len(MODEL_SPECS):
        raise HTTPException(
            status_code=503,
            detail="Deployment models are not ready"
        )


@app.get("/")
@app.get("/health")
def health():
    require_ready()

    return {
        "status": "online",
        "model_loaded": True,
        "backbone": "efficientnet_b0",
        "device": str(DEVICE),
        "models": list(state["models"]),
        "class_count": len(state["classes"])
    }


@app.get("/models")
def available_models():
    require_ready()

    return {
        "models": [
            {
                "id": name,
                "label": label,
                "backbone": backbone,
                "source_run": state["metadata"][name]["source_run"],
                "validation_f1": state["metadata"][name]["validation_f1"]
            }
            for name, (label, backbone) in MODEL_SPECS.items()
        ]
    }


def read_image(file):
    contents = file.file.read(MAX_FILE_SIZE + 1)

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(413, "Image exceeds 5 MB")

    try:
        with Image.open(io.BytesIO(contents)) as image:

            if image.format not in ("JPEG", "PNG"):
                raise HTTPException(400, "Only JPEG and PNG are supported")

            if image.width * image.height > 25000000:
                raise HTTPException(413, "Image dimensions too large")

            return image.convert("RGB")

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):
        raise HTTPException(400, "Invalid or unsupported image")


def predict_image(image, model_id):
    if model_id not in MODEL_SPECS:
        raise HTTPException(400, "Unknown model")

    label, backbone = MODEL_SPECS[model_id]

    tensor = preprocess(image, backbone)

    with torch.inference_mode():
        logits = state["models"][model_id](tensor)

        probabilities = torch.softmax(logits, dim=1)[0]

        confidence, index = probabilities.max(dim=0)

    disease = state["classes"][index.item()]

    return {
        "model_id": model_id,
        "model_name": label,
        "backbone": backbone,
        "disease": disease,
        "confidence": f"{confidence.item() * 100:.2f}%",
        "confidence_score": confidence.item(),
        "treatment": state["treatments"].get(
            disease, "Consult an agricultural expert."
        )
    }


@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    model: str = Form("abcl_adaptive")
):
    require_ready()

    if model not in MODEL_SPECS:
        raise HTTPException(400, "Unknown model")

    image = read_image(file)

    return predict_image(image, model)


@app.post("/compare")
def compare(file: UploadFile = File(...)):
    require_ready()

    image = read_image(file)

    predictions = [
        predict_image(image, model_id)
        for model_id in MODEL_SPECS
    ]

    agreement = len({
        prediction["disease"]
        for prediction in predictions
    }) == 1

    return {
        "predictions": predictions,
        "agreement": agreement,
        "note": "Confidence is not measured accuracy."
    }


@app.get("/research")
def research():
    if state["research"] is None:
        raise HTTPException(503, "Research results unavailable")

    return state["research"]
