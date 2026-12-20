# ARDY Botanical UI

Additive frontend for the `feature/abcl` branch. The original API,
training code and Streamlit frontend are unchanged.

## Run (from repository root, Windows PowerShell)

Stop the previous uvicorn server first (Ctrl+C) if it is using port 8000.

    .\.venv\Scripts\python.exe -m uvicorn plant_doctor.web_abcl:app --port 8000

Open http://127.0.0.1:8000/garden/

The same FastAPI instance serves both the frontend and existing `/health`
and `/predict` endpoints. No CORS setup or Node installation is required.

The UI will say Awaiting model until the real trained checkpoint is configured.
You can still select and preview a local image. Analyze will display the
API's unavailable state, not an invented prediction.

When a compatible trained checkpoint exists, configure MODEL_PATH using the
existing API instructions before starting the above command.

Motion is CSS-based: an isolated transparent foreground leaf sways around its
petiole independently of a fixed laboratory background, using rotation and
perspective. Tracking markers pulse, lighting changes, and the selected image
has a scanning animation only while a request is pending. The two images are
illustrative generated assets, not disease dataset images. The dark/light
theme control stores the selection locally in the browser. The marker animation is decorative and
does not imply lesion localization. Reduced-motion preferences are respected.

Validation: theme switching and local preference storage (JS unit mock),
JS syntax, Python syntax, static routes, and retained health
endpoint were checked using a test FastAPI app. Full browser interaction and
real model predictions need to be verified locally.
