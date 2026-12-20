
import os
import io
import json
import logging
import subprocess

from pathlib import Path
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch

from PIL import Image, UnidentifiedImageError

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from torchvision import models, transforms


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent

MAX_FILE_SIZE = 5 * 1024 * 1024

DEVICE = torch.device("cpu")

logger = logging.getLogger("PlantDoctorABCL")

state = {
    "model": None,
    "classes": [],
    "treatments": {},
    "backbone": None
}


preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def build_model(backbone):

    if backbone == "mobilenet_v2":

        return models.mobilenet_v2(
            weights=None,
            num_classes=23
        )

    if backbone == "efficientnet_b0":

        return models.efficientnet_b0(
            weights=None,
            num_classes=23
        )

    raise ValueError(
        f"Unsupported backbone: {backbone}"
    )


@asynccontextmanager
async def lifespan(app):

    model_path = os.getenv("MODEL_PATH")

    if model_path:

        try:

            checkpoint = torch.load(
                model_path,
                map_location=DEVICE,
                weights_only=True
            )

            config = checkpoint["config"]

            commit = config["dataset_commit"]

            mapping = subprocess.check_output(
                [
                    "git", "show",
                    f"{commit}:experiments/dataset/"
                    "class_mapping.json"
                ],
                cwd=ROOT
            ).decode("utf-8-sig")

            classes = json.loads(mapping)["classes"]

            with open(
                BASE / "treatments.json",
                encoding="utf-8"
            ) as file:

                treatment_data = json.load(file)

            if classes != treatment_data["class_names"]:

                raise ValueError(
                    "Class mapping mismatch"
                )

            model = build_model(
                config["backbone"]
            )

            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True
            )

            model.to(DEVICE)
            model.eval()

            state["model"] = model
            state["classes"] = classes

            state["treatments"] = treatment_data.get(
                "treatments", {}
            )

            state["backbone"] = config["backbone"]

            print("ABCL model loaded successfully")

        except Exception:

            logger.exception(
                "Unable to load trained model"
            )

            state["model"] = None

    else:

        print(
            "MODEL_PATH not set. "
            "Waiting for trained checkpoint."
        )

    yield

    state["model"] = None


app = FastAPI(
    title="Plant Doctor - ABCL",
    lifespan=lifespan
)


@app.get("/")
@app.get("/health")
def health():

    if state["model"] is None:

        raise HTTPException(
            status_code=503,
            detail="Trained model not loaded"
        )

    return {
        "status": "online",
        "model_loaded": True,
        "backbone": state["backbone"]
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):

    if state["model"] is None:

        raise HTTPException(
            status_code=503,
            detail="Trained model not loaded"
        )

    contents = file.file.read(
        MAX_FILE_SIZE + 1
    )

    if len(contents) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds 5 MB"
        )

    try:

        with Image.open(io.BytesIO(contents)) as image:

            if image.format not in ("JPEG", "PNG"):

                raise HTTPException(
                    status_code=400,
                    detail="Only JPEG and PNG are supported"
                )

            if image.width * image.height > 25000000:

                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions too large"
                )

            rgb = np.array(
                image.convert("RGB")
            )

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image"
        )

    rgb = cv2.resize(
        rgb,
        (256, 256)
    )

    image = preprocess(
        Image.fromarray(rgb)
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        logits = state["model"](image)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

        confidence, index = torch.max(
            probabilities,
            dim=0
        )

    disease = state["classes"][
        index.item()
    ]

    treatment = state["treatments"].get(
        disease,
        "Consult an agricultural expert."
    )

    return {
        "disease": disease,

        "confidence":
            f"{confidence.item() * 100:.2f}%",

        "treatment": treatment,

        "backbone": state["backbone"]
    }
