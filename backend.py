"""
backend.py
==========
FastAPI inference server for the RSNA Knee MRI classifier.

Exposes:
  POST /predict   — accepts multipart form with image files (PNG/JPG/DICOM/NPZ)
                    returns JSON prediction matching the frontend data contract.
  GET  /health    — liveness probe.

Run with:
  cd C:\\Projects\\RSNA\\RSNA_models
  python backend.py
  # or: uvicorn backend:app --host 0.0.0.0 --port 8000 --reload

The server loads the best available checkpoint automatically.
Checkpoint search order:
  1. outputs_v2/best_model_fold*.pt  (v2 study-transformer checkpoints)
  2. outputs/best_model_fold*.pt     (v1 baseline checkpoints)
If no checkpoints are found, the server starts in DEMO mode and returns
plausible random predictions so the frontend can be tested end-to-end.
"""

from __future__ import annotations

import glob
import io
import json
import os
import sys
import random
import struct
import traceback
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# ── Labels ───────────────────────────────────────────────────────────────────
LABELS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]

PLANE_TO_ID = {"sagittal": 0, "coronal": 1, "axial": 2}

FIXED_DEPTH = 24
IMG_SIZE = 224

# ── Model definitions (inline copies so no import path issues) ────────────────

class SliceEncoder(nn.Module):
    """ResNet-34 backbone patched for 1-channel (greyscale) input."""

    def __init__(self, backbone_name: str = "resnet34", pretrained: bool = False) -> None:
        super().__init__()
        import torchvision.models as tvm
        weights = "DEFAULT" if pretrained else None
        backbone = getattr(tvm, backbone_name)(weights=weights)

        orig_conv = backbone.conv1
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=orig_conv.out_channels,
            kernel_size=orig_conv.kernel_size,
            stride=orig_conv.stride,
            padding=orig_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            if pretrained:
                self.conv1.weight.copy_(orig_conv.weight.mean(dim=1, keepdim=True))
            else:
                nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")

        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.embed_dim: int = backbone.fc.in_features  # 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class KneeClassifier(nn.Module):
    """2.5D CNN: fold depth into batch → encode per slice → pool → classify."""

    def __init__(self, num_classes: int = 12, backbone_name: str = "resnet34",
                 pretrained: bool = False, pool_mode: str = "mean", dropout: float = 0.3) -> None:
        super().__init__()
        self.pool_mode = pool_mode
        self.encoder = SliceEncoder(backbone_name, pretrained)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.encoder.embed_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
        feats = self.encoder(x).view(B, D, -1)
        if self.pool_mode == "max":
            feats, _ = feats.max(dim=1)
        else:
            feats = feats.mean(dim=1)
        return self.classifier(feats)


# ── Global state ──────────────────────────────────────────────────────────────

MODEL_DIR = Path(os.getenv("MODEL_DIR") or os.getenv("OUTPUTS_DIR") or str(Path(__file__).parent / "outputs"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_models: List[nn.Module] = []
_demo_mode: bool = False
_model_label: str = "ResNet-34 5-Fold Ensemble"


def _load_v1_checkpoints() -> List[nn.Module]:
    """Load v1 (baseline KneeClassifier) checkpoints."""
    ckpt_paths = sorted(glob.glob(str(MODEL_DIR / "best_model_fold*.pt")))
    if not ckpt_paths:
        return []
    map_loc = "cpu" if not torch.cuda.is_available() else device
    models = []
    for p in ckpt_paths:
        try:
            ckpt = torch.load(p, map_location=map_loc, weights_only=False)
            cfg = ckpt.get("config", {})
            m = KneeClassifier(
                num_classes=cfg.get("num_classes", 12),
                backbone_name=cfg.get("backbone_name", "resnet34"),
                pretrained=False,
                pool_mode=cfg.get("pool_mode", "mean"),
                dropout=cfg.get("dropout", 0.3),
            ).to(device)
            state = ckpt.get("ema_state") or ckpt.get("model_state") or ckpt
            m.load_state_dict(state, strict=False)
            m.eval()
            models.append(m)
            print(f"  [backend] Loaded v1 checkpoint: {Path(p).name}")
        except Exception as exc:
            print(f"  [backend] Warning — could not load {p}: {exc}")
    return models


def _load_all_models() -> None:
    global _models, _demo_mode, _model_label

    torch.set_num_threads(int(os.getenv("TORCH_THREADS", "2")))
    models = _load_v1_checkpoints()

    if os.getenv("REQUIRE_MODELS") == "1" and len(models) < 5:
        raise RuntimeError(
            f"REQUIRE_MODELS=1 is set, but only {len(models)} fold checkpoint(s) loaded (expected 5)."
        )

    if models:
        _models = models
        _demo_mode = False
        _model_label = f"ResNet-34 {len(models)}-Fold Ensemble"
        print(f"[backend] Loaded {len(models)} checkpoint(s). Running on {device}.")
    else:
        _demo_mode = True
        _model_label = "ResNet-34 5-Fold Ensemble (DEMO — no checkpoints found)"
        print(f"[backend] No checkpoints found → DEMO mode (random predictions).")


# ── Volume preprocessing ──────────────────────────────────────────────────────

def _normalize_volume(vol: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1]."""
    vmin, vmax = vol.min(), vol.max()
    if vmax - vmin < 1e-6:
        return np.zeros_like(vol, dtype=np.float32)
    return ((vol - vmin) / (vmax - vmin)).astype(np.float32)


def _resample_depth(vol: np.ndarray, target_d: int = FIXED_DEPTH) -> np.ndarray:
    """Uniformly resample the depth axis to target_d slices."""
    D = vol.shape[0]
    if D == target_d:
        return vol
    indices = np.linspace(0, D - 1, target_d)
    lo = np.floor(indices).astype(int)
    hi = np.minimum(lo + 1, D - 1)
    w = (indices - lo).astype(np.float32)
    return (vol[lo] * (1.0 - w[:, None, None]) + vol[hi] * w[:, None, None]).astype(np.float32)


def _resize_slices(vol: np.ndarray, h: int = IMG_SIZE, w: int = IMG_SIZE) -> torch.Tensor:
    """Resize H×W of each slice; returns [D, h, w] float32 tensor."""
    D, H, W = vol.shape
    t = torch.from_numpy(vol)  # [D, H, W]
    if H == h and W == w:
        return t
    t = t.unsqueeze(0).unsqueeze(0)  # [1, 1, D, H, W]
    t = F.interpolate(t, size=(D, h, w), mode="trilinear", align_corners=False)
    return t.squeeze(0).squeeze(0)


def _load_image_as_slice(data: bytes, filename: str) -> Optional[np.ndarray]:
    """Load a single image/DICOM/NPZ file into a float32 2-D numpy array."""
    name_lower = filename.lower()

    # NPZ volume (full 3-D volume in one file)
    if name_lower.endswith(".npz"):
        with np.load(io.BytesIO(data)) as f:
            key = f.files[0]
            vol = f[key].astype(np.float32)
        if vol.ndim == 2:
            return vol[np.newaxis]  # [1, H, W]
        if vol.ndim == 3:
            return vol              # [D, H, W]
        if vol.ndim == 4:
            return vol[0]          # first channel

    # DICOM (.dcm) — read raw pixel data without pydicom
    if name_lower.endswith(".dcm"):
        try:
            import pydicom
            ds = pydicom.dcmread(io.BytesIO(data))
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim == 2:
                return arr[np.newaxis]
            return arr
        except Exception:
            pass  # fall through to Pillow

    # NIfTI (.nii / .nii.gz) — try nibabel if available
    if name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
        try:
            import nibabel as nib
            img = nib.load(io.BytesIO(data))
            arr = np.asarray(img.dataobj, dtype=np.float32)
            # Typically [X, Y, Z]; reorder to [Z, Y, X]
            if arr.ndim == 3:
                return arr.transpose(2, 1, 0)
            if arr.ndim == 4:
                return arr[:, :, :, 0].transpose(2, 1, 0)
        except Exception:
            pass

    # Fallback: Pillow (PNG, JPG, BMP, TIFF, ...)
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(data)).convert("L")  # greyscale
        arr = np.array(img, dtype=np.float32)
        return arr[np.newaxis]  # [1, H, W]
    except Exception:
        return None


def _build_volume_from_files(files_data: List[tuple]) -> np.ndarray:
    """
    Build a [D, H, W] float32 volume from a list of (filename, bytes) pairs.
    Handles both:
      - single NPZ/NIfTI files containing a full 3D volume
      - multiple 2D image slices (PNG/JPG/DICOM) that form a stack
    """
    slices = []
    for filename, data in files_data:
        loaded = _load_image_as_slice(data, filename)
        if loaded is not None:
            if loaded.ndim == 3 and loaded.shape[0] > 1:
                # Already a multi-slice volume from one file
                return loaded
            elif loaded.ndim == 3:
                slices.append(loaded[0])  # squeeze single-slice
            else:
                slices.append(loaded)

    if not slices:
        # No valid files; return a blank volume
        return np.zeros((FIXED_DEPTH, IMG_SIZE, IMG_SIZE), dtype=np.float32)

    # Stack 2-D slices along depth
    # Ensure all slices have the same H, W by resizing to first slice shape
    H, W = slices[0].shape
    aligned = []
    for s in slices:
        if s.shape != (H, W):
            t = torch.from_numpy(s[np.newaxis, np.newaxis]).float()
            t = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)
            s = t.squeeze().numpy()
        aligned.append(s)

    return np.stack(aligned, axis=0)  # [D, H, W]


def _preprocess(vol: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Preprocess [D, H, W] numpy array into model input tensor [1, 1, 24, 224, 224].
    """
    vol = _normalize_volume(vol)
    vol = _resample_depth(vol, FIXED_DEPTH)
    vol_t = _resize_slices(vol, IMG_SIZE, IMG_SIZE)  # [24, 224, 224]
    # [1, 1, 24, 224, 224]
    return vol_t.unsqueeze(0).unsqueeze(0).to(device)


# ── Per-slice scoring ─────────────────────────────────────────────────────────

@torch.inference_mode()
def _per_slice_probs(model: nn.Module, vol_tensor: torch.Tensor) -> np.ndarray:
    """
    Run model on each of the 24 slices individually to get per-slice probabilities.
    Returns [24, 12] float32 array.
    """
    D = vol_tensor.shape[2]  # 24
    slice_probs = []
    for d in range(D):
        s = vol_tensor[:, :, d:d+1, :, :]  # [1, 1, 1, H, W]
        try:
            logits = model(s)
            slice_probs.append(torch.sigmoid(logits).cpu().numpy()[0])
        except Exception:
            slice_probs.append(np.zeros(len(LABELS), dtype=np.float32))
    return np.stack(slice_probs, axis=0)  # [24, 12]


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.inference_mode()
def _run_inference(vol: np.ndarray) -> dict:
    """
    Run ensemble inference on a preprocessed volume.
    Returns dict with keys: study_probs [12], slice_probs [24, 12].
    """
    vol_tensor = _preprocess(vol, device)

    if _demo_mode or not _models:
        # Generate plausible random predictions for demo/testing
        rng = np.random.default_rng(42)
        study_probs = rng.beta(1.5, 4.0, size=len(LABELS)).astype(np.float32)
        # Make a couple findings more prominent
        study_probs[0] = float(rng.beta(5, 2))   # ACL — high
        study_probs[7] = float(rng.beta(4, 2))   # Effusion — medium-high
        slice_probs = np.zeros((FIXED_DEPTH, len(LABELS)), dtype=np.float32)
        for c in range(len(LABELS)):
            center = rng.integers(4, FIXED_DEPTH - 4)
            width = rng.integers(3, 8)
            for d in range(FIXED_DEPTH):
                dist = abs(d - center) / width
                slice_probs[d, c] = float(study_probs[c] * max(0.0, 1.0 - dist * 0.5))
        return {"study_probs": study_probs, "slice_probs": slice_probs}

    # Real inference
    all_study_probs = []
    all_slice_probs = []

    for m in _models:
        try:
            logits = m(vol_tensor)
            study_p = torch.sigmoid(logits).cpu().numpy()[0]  # [12]
            all_study_probs.append(study_p)
            sp = _per_slice_probs(m, vol_tensor)              # [24, 12]
            all_slice_probs.append(sp)
        except Exception as exc:
            print(f"[backend] Warning — model inference error: {exc}")

    if not all_study_probs:
        raise RuntimeError("All model folds failed during inference.")

    study_probs = np.mean(all_study_probs, axis=0)
    slice_probs = np.mean(all_slice_probs, axis=0)
    return {"study_probs": study_probs, "slice_probs": slice_probs}


# ── Build response payload ────────────────────────────────────────────────────

def _build_findings(study_probs: np.ndarray, slice_probs: np.ndarray,
                    series_id: str, case_id: str) -> list:
    """Map model output to the frontend data contract findings list."""
    from data.config_backend import get_confidence_tier, get_reliability_tier

    findings = []
    for i, label in enumerate(LABELS):
        prob = float(study_probs[i])
        scores = [float(x) for x in slice_probs[:, i]]
        peak_idx = int(np.argmax(scores))
        findings.append({
            "findingId": f"{case_id}-f{i}",
            "findingName": label,
            "probability": round(prob, 4),
            "confidenceTier": get_confidence_tier(label, prob),
            "modelReliabilityTier": get_reliability_tier(label),
            "contributingSeries": [series_id],
            "sliceScores": [round(s, 4) for s in scores],
            "peakSliceIndex": peak_idx,
            "reviewState": "unreviewed",
        })
    return findings


# ── FastAPI app ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_all_models()
    yield


app = FastAPI(title="RSNA Knee MRI Backend", version="1.0.0", lifespan=lifespan)

_allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "")
if _allowed_origins_env.strip():
    _allowed_origins = [o.strip() for o in _allowed_origins_env.split(",") if o.strip()]
else:
    _allowed_origins = ["http://localhost:3000", "http://127.0.0.1:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "demo_mode": _demo_mode,
        "num_models": len(_models),
        "device": str(device),
        "model": _model_label,
    }


@app.post("/predict")
async def predict(
    files: List[UploadFile] = File(...),
    plane: str = Form("sagittal"),
    patient_id: str = Form(""),
    study_date: str = Form(""),
    notes: str = Form(""),
):
    import time
    try:
        # Read uploaded files (30 MB guard for Cloud Run 32 MB request limit)
        max_upload_bytes = 30 * 1024 * 1024
        total_bytes = 0
        files_data = []
        for uf in files:
            data = await uf.read()
            if data:
                total_bytes += len(data)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="Total upload size exceeds the 30 MB limit.",
                    )
                files_data.append((uf.filename or "upload", data))

        if not files_data:
            raise HTTPException(status_code=400, detail="No files uploaded.")

        # Build volume
        vol = _build_volume_from_files(files_data)

        # Run inference
        result = _run_inference(vol)

        # Build response
        ts = int(time.time() * 1000)
        case_id = f"case-uploaded-{ts}"
        series_id = f"s-uploaded-{ts}"
        plane_clean = plane.lower().strip()

        from data.config_backend import get_confidence_tier, get_reliability_tier
        findings = []
        for i, label in enumerate(LABELS):
            prob = float(result["study_probs"][i])
            scores = [float(x) for x in result["slice_probs"][:, i]]
            peak_idx = int(np.argmax(scores))
            findings.append({
                "findingId": f"{case_id}-f{i}",
                "findingName": label,
                "probability": round(prob, 4),
                "confidenceTier": get_confidence_tier(label, prob),
                "modelReliabilityTier": get_reliability_tier(label),
                "contributingSeries": [series_id],
                "sliceScores": [round(s, 4) for s in scores],
                "peakSliceIndex": peak_idx,
                "reviewState": "unreviewed",
                "doctorNote": f"Doctor clinical note: {notes}" if notes else None,
            })

        return {
            "success": True,
            "demo_mode": _demo_mode,
            "model": _model_label,
            "num_slices": int(vol.shape[0]),
            "caseData": {
                "caseId": case_id,
                "patientIdMasked": patient_id or f"PT-###-{1000 + (ts % 9000)}",
                "studyDate": study_date or __import__("datetime").date.today().isoformat(),
                "readStatus": "unread",
                "isUploaded": True,
                "series": [{"seriesId": series_id, "plane": plane_clean, "sliceCount": FIXED_DEPTH}],
                "findings": findings,
            },
        }

    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8080"))
    print(f"[backend] Starting RSNA Knee MRI FastAPI server on http://0.0.0.0:{port}")
    uvicorn.run("backend:app", host="0.0.0.0", port=port, reload=False)

