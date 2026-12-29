"""FastAPI HTTP wrapper around RSNA_model/predict.py for Cloud Run deployment."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import tempfile
import threading

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from predict import load_ensemble, predict_study

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUTS_DIR = Path(os.getenv("OUTPUTS_DIR", str(BASE_DIR / "outputs")))
API_KEY = os.getenv("API_KEY", "").strip()
MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB

_model_lock = threading.Lock()


def _safe_filename(filename: str | None) -> str:
    """Sanitize an uploaded filename to a safe basename."""
    base = Path(filename or "upload.bin").name
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    return cleaned or "upload.bin"


def _load_models_into_state(app: FastAPI) -> None:
    """Load the 5-fold PyTorch ensemble once under a lock."""
    with _model_lock:
        if getattr(app.state, "models", None) is not None:
            return
        try:
            app.state.model_error = None
            app.state.models = load_ensemble(DEFAULT_OUTPUTS_DIR)
        except Exception as exc:
            app.state.model_error = str(exc)
            raise
        finally:
            app.state.models_loading = False


def _get_models(app: FastAPI):
    """Return loaded models, waiting for background load (or loading on demand) if needed."""
    models = getattr(app.state, "models", None)
    if models is not None:
        return models
    _load_models_into_state(app)
    return app.state.models


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start loading the 5-fold ensemble in the background so $PORT binds immediately."""
    app.state.models = None
    app.state.model_error = None
    app.state.models_loading = True
    threading.Thread(target=_load_models_into_state, args=(app,), daemon=True).start()
    yield
    app.state.models = None


app = FastAPI(
    title="KneeSight RSNA Inference API",
    version="1.0.0",
    lifespan=lifespan,
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    """Health check endpoint for Cloud Run readiness."""
    models = getattr(app.state, "models", None) or []
    return {
        "status": "ok",
        "models_loaded": len(models),
        "loading": bool(getattr(app.state, "models_loading", False)),
        "error": getattr(app.state, "model_error", None),
    }


@app.post("/predict")
async def predict(
    files: list[UploadFile] = File(...),
    x_api_key: str | None = Header(default=None),
) -> dict:
    """Run knee MRI inference on an uploaded .zip, .npz, or set of DICOM files."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    non_empty_files = [f for f in files if f and f.filename]
    if not non_empty_files:
        raise HTTPException(
            status_code=400,
            detail="Empty upload: please attach a study .zip, .npz, or DICOM files.",
        )

    total_bytes = 0
    with tempfile.TemporaryDirectory(prefix="mri_upload_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        is_single_archive = len(non_empty_files) == 1 and non_empty_files[0].filename.lower().endswith(
            (".zip", ".npz")
        )

        target_input: Path = tmp_path
        for idx, upload in enumerate(non_empty_files):
            content = await upload.read()
            if not content:
                continue
            total_bytes += len(content)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                )
            safe_name = _safe_filename(upload.filename)
            dest = tmp_path / (safe_name if is_single_archive else f"{idx:04d}_{safe_name}")
            dest.write_bytes(content)
            if is_single_archive:
                target_input = dest

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded files are empty.")

        try:
            models = _get_models(app)
            return predict_study(
                str(target_input),
                DEFAULT_OUTPUTS_DIR,
                models=models,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
