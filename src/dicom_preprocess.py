"""
src/dicom_preprocess.py
=======================
Frozen DICOM-to-volume preprocessing pipeline recovered in Phase 4.

Converts a list of single-frame DICOM datasets belonging to one series into
the exact (24, 224, 224) uint8 volume expected by KneeMRIDataset / KneeClassifier.
"""

from typing import Sequence

import cv2
import numpy as np
import pydicom


FIXED_DEPTH = 24
TARGET_SIZE = (224, 224)


def select_depth_indices(num_slices: int, target_depth: int = FIXED_DEPTH) -> list[int]:
    """Select ``target_depth`` slice indices from ``num_slices`` sorted slices."""
    if num_slices < 1:
        raise ValueError("Series contains 0 slices.")
    if num_slices < target_depth:
        return list(range(num_slices)) + [num_slices - 1] * (target_depth - num_slices)
    if num_slices == target_depth:
        return list(range(target_depth))
    return np.linspace(0, num_slices - 1, target_depth).astype(int).tolist()


def preprocess_dicom_series(datasets: Sequence[pydicom.Dataset]) -> np.ndarray:
    """
    Convert a sequence of pydicom Datasets for a single series into a
    (24, 224, 224) uint8 numpy array.

    Raises ValueError on:
      - Empty series
      - Multi-frame DICOMs
      - Missing or duplicate InstanceNumber
      - Unverified PhotometricInterpretation (including MONOCHROME1)
    """
    if not datasets:
        raise ValueError("No DICOM datasets provided for series.")

    seen_inst: set[int] = set()
    validated: list[tuple[int, pydicom.Dataset]] = []

    for ds in datasets:
        num_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
        if num_frames > 1:
            raise ValueError(
                f"Multi-frame DICOM is not supported (NumberOfFrames={num_frames})."
            )

        photo = str(getattr(ds, "PhotometricInterpretation", "")).strip().upper()
        if photo == "MONOCHROME1":
            raise ValueError(
                "MONOCHROME1 PhotometricInterpretation is not verified and is rejected."
            )
        if photo != "MONOCHROME2":
            raise ValueError(
                f"Unsupported PhotometricInterpretation '{photo}'; expected MONOCHROME2."
            )

        inst_raw = getattr(ds, "InstanceNumber", None)
        if inst_raw is None or str(inst_raw).strip() == "":
            raise ValueError(
                "Missing InstanceNumber in DICOM header; cannot determine slice order."
            )
        try:
            inst_num = int(inst_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid InstanceNumber '{inst_raw}'.") from exc

        if inst_num in seen_inst:
            raise ValueError(
                f"Duplicate InstanceNumber {inst_num} in series; cannot determine unique slice order."
            )
        seen_inst.add(inst_num)
        validated.append((inst_num, ds))

    # Sort ascending by InstanceNumber
    validated.sort(key=lambda pair: pair[0])
    sorted_ds = [pair[1] for pair in validated]

    idxs = select_depth_indices(len(sorted_ds), FIXED_DEPTH)

    out_slices: list[np.ndarray] = []
    for idx in idxs:
        ds = sorted_ds[idx]
        arr = ds.pixel_array
        if arr.ndim != 2:
            raise ValueError(
                f"Expected 2D grayscale slice, got shape {arr.shape}."
            )
        s = arr.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        inter = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        s = s * slope + inter

        mn = float(s.min())
        mx = float(s.max())
        if mx - mn > 0.0:
            sn = ((s - mn) / (mx - mn) * 255.0).astype(np.uint8)
        else:
            sn = np.zeros_like(s, dtype=np.uint8)

        resized = cv2.resize(sn, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        out_slices.append(resized)

    return np.stack(out_slices, axis=0)
