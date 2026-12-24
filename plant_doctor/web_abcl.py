"""Serve the botanical interface alongside the ABCL inference API."""

import json
from pathlib import Path

from fastapi import HTTPException
from fastapi.staticfiles import StaticFiles

from plant_doctor.api_abcl import app, DEPLOYMENT

BASE = Path(__file__).resolve().parent
CHALLENGE = DEPLOYMENT / "background_challenge"


@app.get("/background-challenge")
def background_challenge():
    path = CHALLENGE / "challenge.json"

    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Background challenge data unavailable"
        )

    return json.loads(path.read_text(encoding="utf-8"))


if (CHALLENGE / "images").is_dir():
    app.mount(
        "/challenge-images",
        StaticFiles(directory=CHALLENGE / "images"),
        name="challenge-images"
    )


app.mount(
    "/garden",
    StaticFiles(directory=BASE / "garden", html=True),
    name="garden"
)
