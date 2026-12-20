"""Serve the botanical interface alongside the existing ABCL inference API."""
from pathlib import Path

from fastapi.staticfiles import StaticFiles
from plant_doctor.api_abcl import app

app.mount(
    "/garden",
    StaticFiles(directory=Path(__file__).resolve().parent / "garden", html=True),
    name="garden",
)
