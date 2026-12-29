import argparse
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
import pydicom
import torch

# Ensure RSNA_model directory is on path
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from src.dicom_preprocess import FIXED_DEPTH, preprocess_dicom_series, select_depth_indices
from src.model import KneeClassifier

ALL_FINDINGS = [
    "ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
    "Medial OA", "Lateral OA", "PF OA", "Effusion",
    "Synovitis", "Baker's", "Contusion", "Fracture",
]

findingReliability = {
    "Medial Meniscus": {"tier": "high"},
    "Medial OA":       {"tier": "high"},
    "Effusion":        {"tier": "high"},
    "Baker's":         {"tier": "high"},
    "Fracture":        {"tier": "high"},
    "ACL":             {"tier": "high"},
    "Synovitis":       {"tier": "moderate"},
    "PF OA":           {"tier": "moderate"},
    "Lateral OA":      {"tier": "moderate"},
    "Contusion":       {"tier": "verify"},
    "Lateral Meniscus":{"tier": "verify"},
    "MCL":             {"tier": "verify"},
}

confidenceThresholds = {
    "ACL":              {"high": 0.70, "medium": 0.40},
    "MCL":              {"high": 0.65, "medium": 0.35},
    "Medial Meniscus":  {"high": 0.72, "medium": 0.42},
    "Lateral Meniscus": {"high": 0.65, "medium": 0.38},
    "Medial OA":        {"high": 0.75, "medium": 0.45},
    "Lateral OA":       {"high": 0.70, "medium": 0.40},
    "PF OA":            {"high": 0.68, "medium": 0.38},
    "Effusion":         {"high": 0.72, "medium": 0.42},
    "Synovitis":        {"high": 0.65, "medium": 0.38},
    "Baker's":          {"high": 0.70, "medium": 0.40},
    "Contusion":        {"high": 0.62, "medium": 0.35},
    "Fracture":         {"high": 0.80, "medium": 0.50},
}

MAX_ZIP_FILES = 2000
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MB


def getConfidenceTier(findingName: str, probability: float) -> str:
    thresh = confidenceThresholds.get(findingName, {"high": 0.70, "medium": 0.40})
    if probability >= thresh["high"]:
        return "high"
    if probability >= thresh["medium"]:
        return "medium"
    return "low"


def load_ensemble(outputs_dir: Path) -> list[KneeClassifier]:
    ckpt_paths = sorted(outputs_dir.glob("best_model_fold*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No checkpoint files found in {outputs_dir}")

    models: list[KneeClassifier] = []
    for path in ckpt_paths:
        m = KneeClassifier(num_classes=12, backbone_name="resnet34", pretrained=False)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state"] if "model_state" in ckpt else ckpt
        m.load_state_dict(state_dict)
        m.eval()
        models.append(m)
    return models


def normalize_volume(vol_uint8: np.ndarray) -> torch.Tensor:
    """Exact KneeMRIDataset._normalize volume-level min-max scaling to [0, 1]."""
    vol = vol_uint8.astype(np.float32)
    v_min = float(vol.min())
    v_max = float(vol.max())
    if v_max - v_min < 1e-6:
        vol = np.zeros_like(vol, dtype=np.float32)
    else:
        vol = (vol - v_min) / (v_max - v_min)
    return torch.from_numpy(vol).unsqueeze(0).unsqueeze(0).float()


def _is_unsafe_zip_path(name: str) -> bool:
    if not name or name.startswith(("/", "\\")) or ":" in name:
        return True
    norm = name.replace("\\", "/")
    parts = PurePosixPath(norm).parts
    return any(p in ("..", "") for p in parts)


def _is_ignored_archive_entry(name: str) -> bool:
    norm = name.replace("\\", "/")
    parts = PurePosixPath(norm).parts
    return "__MACOSX" in parts or PurePosixPath(norm).name.startswith(".")


def _read_dicom_bytes(raw_bytes: bytes, label: str) -> pydicom.Dataset:
    try:
        return pydicom.dcmread(io.BytesIO(raw_bytes), force=False)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupt DICOM file '{label}': {exc}") from exc


def _infer_plane_from_dataset(ds: pydicom.Dataset) -> str | None:
    """Infer MRI acquisition plane ('sagittal', 'coronal', 'axial') from DICOM metadata."""
    iop = getattr(ds, "ImageOrientationPatient", None)
    if iop is not None and len(iop) == 6:
        try:
            row = np.array([float(iop[0]), float(iop[1]), float(iop[2])])
            col = np.array([float(iop[3]), float(iop[4]), float(iop[5])])
            normal = np.abs(np.cross(row, col))
            axis = int(np.argmax(normal))
            if axis == 0:
                return "sagittal"
            if axis == 1:
                return "coronal"
            return "axial"
        except Exception:
            pass
    desc = str(getattr(ds, "SeriesDescription", "")).lower()
    if "sag" in desc:
        return "sagittal"
    if "cor" in desc:
        return "coronal"
    if "ax" in desc:
        return "axial"
    return None


def load_study_series(
    input_path: str,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, int],
    dict[str, list[str]],
    dict[str, dict[str, str | None]],
]:
    """
    Load a study (.zip, directory of DICOMs, or single .npz) into memory,
    group DICOMs by SeriesInstanceUID, and preprocess each series via the
    frozen ``preprocess_dicom_series`` function.

    Returns
    -------
    volumes_by_series : dict[series_uid -> (24, 224, 224) uint8 ndarray]
    real_depth_by_series : dict[series_uid -> int number of real DICOM slices]
    sop_uids_by_series : dict[series_uid -> list[str] SOPInstanceUIDs sorted by InstanceNumber]
    series_meta : dict[series_uid -> {"description": str, "plane": str | None}]
    """
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if p.is_file() and p.suffix.lower() == ".npz":
        with np.load(p) as f:
            arr = f[f.files[0]]
        if arr.ndim != 3 or arr.shape[0] < 1:
            raise ValueError(f"Invalid .npz volume shape: {arr.shape}")
        suid = p.stem
        depth = int(arr.shape[0])
        return (
            {suid: arr.astype(np.uint8)},
            {suid: depth},
            {suid: [f"{suid}.{i}" for i in range(depth)]},
            {suid: {"description": suid, "plane": None}},
        )

    datasets_by_series: dict[str, list[pydicom.Dataset]] = defaultdict(list)

    if p.is_file() and p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            infos = zf.infolist()
            file_infos = [i for i in infos if not i.is_dir()]
            if len(file_infos) > MAX_ZIP_FILES:
                raise ValueError(
                    f"Zip archive exceeds maximum file count ({len(file_infos)} > {MAX_ZIP_FILES})."
                )
            total_uncompressed = 0
            for info in file_infos:
                if _is_unsafe_zip_path(info.filename):
                    raise ValueError(f"Unsafe zip entry path blocked: '{info.filename}'")
                # Block symlinks inside zip
                if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                    raise ValueError(f"Symlink entry blocked in zip: '{info.filename}'")
                if _is_ignored_archive_entry(info.filename):
                    continue
                total_uncompressed += info.file_size
                if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
                    raise ValueError(
                        f"Zip uncompressed size exceeds {MAX_UNCOMPRESSED_BYTES // (1024 * 1024)} MB limit."
                    )
                raw = zf.read(info.filename)
                if len(raw) == 0:
                    raise ValueError(f"Empty file in zip archive: '{info.filename}'")
                ds = _read_dicom_bytes(raw, Path(info.filename).name)
                suid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
                if not suid:
                    raise ValueError(f"Missing SeriesInstanceUID in '{Path(info.filename).name}'.")
                datasets_by_series[suid].append(ds)

    elif p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.is_file() and not f.name.startswith("."))
        if not files:
            raise ValueError("Empty upload: no files found in directory.")
        for fpath in files:
            if fpath.is_symlink():
                raise ValueError(f"Symlink file blocked: '{fpath.name}'")
            raw = fpath.read_bytes()
            if len(raw) == 0:
                raise ValueError(f"Empty file uploaded: '{fpath.name}'")
            ds = _read_dicom_bytes(raw, fpath.name)
            suid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
            if not suid:
                raise ValueError(f"Missing SeriesInstanceUID in '{fpath.name}'.")
            datasets_by_series[suid].append(ds)
    else:
        raise ValueError(
            f"Unsupported input '{p.name}'. Upload a study .zip, DICOM directory, or .npz volume."
        )

    if not datasets_by_series:
        raise ValueError("Empty upload: no valid DICOM series found.")

    volumes_by_series: dict[str, np.ndarray] = {}
    real_depth_by_series: dict[str, int] = {}
    sop_uids_by_series: dict[str, list[str]] = {}
    series_meta: dict[str, dict[str, str | None]] = {}

    for suid in sorted(datasets_by_series.keys()):
        ds_list = datasets_by_series[suid]
        try:
            vol_uint8 = preprocess_dicom_series(ds_list)
        except Exception as exc:
            raise ValueError(f"Series {suid} rejected: {exc}") from exc

        sorted_ds = sorted(ds_list, key=lambda d: int(getattr(d, "InstanceNumber")))
        sop_uids = [
            str(getattr(d, "SOPInstanceUID", "")).strip() or f"{suid}.{idx}"
            for idx, d in enumerate(sorted_ds)
        ]

        volumes_by_series[suid] = vol_uint8
        real_depth_by_series[suid] = len(sorted_ds)
        sop_uids_by_series[suid] = sop_uids
        series_meta[suid] = {
            "description": str(getattr(sorted_ds[0], "SeriesDescription", "")).strip(),
            "plane": _infer_plane_from_dataset(sorted_ds[0]),
        }

    return volumes_by_series, real_depth_by_series, sop_uids_by_series, series_meta


def run_series_inference(
    models: list[KneeClassifier],
    vol_uint8: np.ndarray,
    real_depth: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """
    Run 5-fold ensemble on one preprocessed (24, 224, 224) uint8 series.
    Returns:
      series_probs: [12] float32
      real_slice_probs: [N_real_displayed, 12] float32 (no padded repeats)
      slice_indices: list[int] mapping each score row to its 0-based sorted DICOM slice index
    """
    volume_tensor = normalize_volume(vol_uint8)  # [1, 1, 24, 224, 224]
    x_slices = volume_tensor.squeeze(0).permute(1, 0, 2, 3)  # [24, 1, 224, 224]

    with torch.no_grad():
        all_logits = []
        all_slice_logits = []
        for m in models:
            all_logits.append(m(volume_tensor))  # [1, 12]
            slice_feats = m.encoder(x_slices)    # [24, 512]
            all_slice_logits.append(m.classifier[1](slice_feats))  # [24, 12] (includes bias)

        avg_logits = torch.stack(all_logits, dim=0).mean(dim=0)
        series_probs = torch.sigmoid(avg_logits).squeeze(0).cpu().numpy()

        avg_slice_logits = torch.stack(all_slice_logits, dim=0).mean(dim=0)
        slice_probs_24 = torch.sigmoid(avg_slice_logits).cpu().numpy()  # [24, 12]

    if real_depth < FIXED_DEPTH:
        real_slice_probs = slice_probs_24[:real_depth]
        slice_indices = list(range(real_depth))
    else:
        real_slice_probs = slice_probs_24
        slice_indices = select_depth_indices(real_depth, FIXED_DEPTH)

    return series_probs, real_slice_probs, slice_indices


def run_study_inference(
    models: list[KneeClassifier],
    volumes_by_series: dict[str, np.ndarray],
    real_depth_by_series: dict[str, int],
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray, list[int]]]]:
    """
    Run inference on every series in the study and mean-pool series sigmoid
    probabilities per study (matching diagnose_fold0.py / baseline_oof_study.csv).
    """
    series_probs_list = []
    per_series_outputs: dict[str, tuple[np.ndarray, np.ndarray, list[int]]] = {}

    for suid in sorted(volumes_by_series.keys()):
        s_probs, s_slice_probs, s_slice_idxs = run_series_inference(
            models, volumes_by_series[suid], real_depth_by_series[suid]
        )
        series_probs_list.append(s_probs)
        per_series_outputs[suid] = (s_probs, s_slice_probs, s_slice_idxs)

    study_probs = np.mean(np.stack(series_probs_list, axis=0), axis=0)
    return study_probs, per_series_outputs


def predict_study(
    input_path: str,
    outputs_dir: Path,
    models: list[KneeClassifier] | None = None,
) -> dict:
    """Run end-to-end study inference and return the structured JSON-serializable result."""
    loaded_models = models if models is not None else load_ensemble(outputs_dir)
    volumes_by_series, real_depth_by_series, sop_uids_by_series, series_meta = load_study_series(
        input_path
    )
    study_probs, per_series_outputs = run_study_inference(
        loaded_models, volumes_by_series, real_depth_by_series
    )

    sorted_suids = sorted(volumes_by_series.keys())
    series_results = []
    for suid in sorted_suids:
        s_probs, s_slice_probs, s_slice_idxs = per_series_outputs[suid]
        sop_uids = sop_uids_by_series[suid]
        slice_sop_uids = [sop_uids[i] for i in s_slice_idxs]

        series_findings = []
        for idx, name in enumerate(ALL_FINDINGS):
            prob = float(s_probs[idx])
            s_scores = [round(float(x), 6) for x in s_slice_probs[:, idx]]
            best_pos = int(np.argmax(s_scores))
            series_findings.append({
                "findingName": name,
                "probability": round(prob, 4),
                "sliceScores": s_scores,
                "sliceIndices": s_slice_idxs,
                "sliceSopInstanceUids": slice_sop_uids,
                "peakSliceIndex": int(s_slice_idxs[best_pos]),
                "peakSopInstanceUid": slice_sop_uids[best_pos],
            })

        series_results.append({
            "seriesInstanceUid": suid,
            "seriesDescription": series_meta[suid]["description"],
            "plane": series_meta[suid]["plane"],
            "numSlices": real_depth_by_series[suid],
            "sopInstanceUids": sop_uids,
            "findings": series_findings,
        })

    primary_suid = sorted_suids[0]
    _, primary_slice_probs, primary_slice_indices = per_series_outputs[primary_suid]
    primary_sop_uids = sop_uids_by_series[primary_suid]
    primary_slice_sop_uids = [primary_sop_uids[i] for i in primary_slice_indices]

    findings_result = []
    for idx, name in enumerate(ALL_FINDINGS):
        prob = float(study_probs[idx])
        s_scores = [round(float(x), 6) for x in primary_slice_probs[:, idx]]
        best_pos = int(np.argmax(s_scores))
        peak_slice = int(primary_slice_indices[best_pos])

        findings_result.append({
            "findingId": f"upload-f{idx}",
            "findingName": name,
            "probability": round(prob, 4),
            "confidenceTier": getConfidenceTier(name, prob),
            "modelReliabilityTier": findingReliability[name]["tier"],
            "peakSliceIndex": peak_slice,
            "peakSopInstanceUid": primary_slice_sop_uids[best_pos],
            "sliceScores": s_scores,
            "sliceIndices": primary_slice_indices,
            "sliceSopInstanceUids": primary_slice_sop_uids,
        })

    return {
        "success": True,
        "hasSpatialHeatmap": False,
        "num_series": len(volumes_by_series),
        "series_uids": sorted_suids,
        "num_slices": real_depth_by_series[primary_suid],
        "seriesResults": series_results,
        "findings": findings_result,
        "model": "ResNet-34 5-Fold Ensemble (PyTorch)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict knee abnormality probabilities using trained ensemble")
    parser.add_argument("--input", type=str, required=True, help="Input study .zip, DICOM directory, or .npz file")
    parser.add_argument("--outputs_dir", type=str, default=str(current_dir / "outputs"))
    args = parser.parse_args()

    try:
        result = predict_study(args.input, Path(args.outputs_dir))
        print(json.dumps(result))

    except Exception as e:
        err_res = {
            "success": False,
            "error": str(e),
        }
        print(json.dumps(err_res))
        sys.exit(1)


if __name__ == "__main__":
    main()
