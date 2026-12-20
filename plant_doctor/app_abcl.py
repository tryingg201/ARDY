import os
import streamlit as st

from frontend import render_plant_doctor_ui

st.set_page_config(
    page_title="ARDY - Plant Doctor",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 ARDY - Plant Doctor")
st.caption("Crop Disease Classification")

api_url = os.getenv(
    "PLANT_DOCTOR_URL",
    "http://127.0.0.1:8000"
)

st.info(
    "Predictions are model estimates. "
    "Consult an agricultural expert to confirm diagnosis."
)

render_plant_doctor_ui(
    plant_doctor_url=api_url,
    key_suffix="abcl",
    style="dashboard"
)
