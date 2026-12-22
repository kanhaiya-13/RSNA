"""
test_parity.py
==============
End-to-end parity, study-pooling, slice-score, security, and error-handling
tests for RSNA_model/predict.py and src/dicom_preprocess.py.
"""

import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from predict import load_ensemble, load_study_series, run_series_inference, run_study_inference
from src.dicom_preprocess import preprocess_dicom_series

SC = Path(r"C:\Users\yadav\.gemini\antigravity\brain\d1a3f5d5-a34a-4559-b95b-70b6be2aadc9\scratch")
TEST_DIR = SC / "phase3" / "test"
NPZ_DIR = SC / "phase3" / "npz"


def run_cli(input_path: Path) -> tuple[int, dict]:
    res = subprocess.run(
        [sys.executable, str(ROOT / "predict.py"), "--input", str(input_path)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    data = json.loads(res.stdout.strip())
    return res.returncode, data


def test_full_study_zip_parity():
    # Use 2 untouched complete test series: D=11 (24592515) and D=24 (10698105)
    s1 = "1.2.826.0.1.3680043.8.498.95884882050125967983382430085124592515"
    s2 = "1.2.826.0.1.3680043.8.498.11416464853182626707737982439110698105"
    s1_dir = TEST_DIR / s1
    s2_dir = TEST_DIR / s2
    assert s1_dir.exists() and s2_dir.exists(), "Reference test series not found."

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "study.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for p in sorted(s1_dir.glob("*.dcm")):
                zf.write(p, arcname=f"series1/{p.name}")
            for p in sorted(s2_dir.glob("*.dcm")):
                zf.write(p, arcname=f"series2/{p.name}")

        code, out = run_cli(zip_path)
        assert code == 0 and out["success"] is True, f"CLI failed: {out}"
        assert out["num_series"] == 2
        assert out["num_slices"] == 24  # sorted(s1, s2)[0] is s2 (1141646... < 9588488...)

        # Verify against original .npz volumes directly
        models = load_ensemble(ROOT / "outputs")
        orig1 = np.load(NPZ_DIR / f"{s1}.npz")["data"]
        orig2 = np.load(NPZ_DIR / f"{s2}.npz")["data"]
        p1, _, _ = run_series_inference(models, orig1, 11)
        p2, _, _ = run_series_inference(models, orig2, 24)
        expected_study = np.mean(np.stack([p1, p2], axis=0), axis=0)

        for idx, f in enumerate(out["findings"]):
            diff = abs(f["probability"] - round(float(expected_study[idx]), 4))
            assert diff <= 1e-4, f"Prob mismatch for {f['findingName']}: {diff}"

        # Verify D < 24 slice-score strip has no padded repeats
        s1_zip = Path(tmp) / "s1_only.zip"
        with zipfile.ZipFile(s1_zip, "w") as zf:
            for p in sorted(s1_dir.glob("*.dcm")):
                zf.write(p, arcname=p.name)
        code1, out1 = run_cli(s1_zip)
        assert code1 == 0 and out1["success"] is True
        assert out1["num_slices"] == 11
        for f in out1["findings"]:
            assert len(f["sliceScores"]) == 11, f"Expected 11 real slice scores, got {len(f['sliceScores'])}"
            assert f["sliceIndices"] == list(range(11))
            assert 0 <= f["peakSliceIndex"] < 11

    print("[PASS] Full multi-series study .zip parity & D=11 slice-score strip")


def test_error_and_security_cases():
    s1 = "1.2.826.0.1.3680043.8.498.95884882050125967983382430085124592515"
    sample_dcm = sorted((TEST_DIR / s1).glob("*.dcm"))[0]

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        # 1. Empty directory
        empty_dir = tdir / "empty_dir"
        empty_dir.mkdir()
        code, out = run_cli(empty_dir)
        assert code != 0 and out["success"] is False and "Empty" in out["error"]

        # 2. Empty zip
        empty_zip = tdir / "empty.zip"
        with zipfile.ZipFile(empty_zip, "w"):
            pass
        code, out = run_cli(empty_zip)
        assert code != 0 and out["success"] is False and "Empty" in out["error"]

        # 3. Corrupt DICOM
        corrupt_zip = tdir / "corrupt.zip"
        with zipfile.ZipFile(corrupt_zip, "w") as zf:
            zf.writestr("bad.dcm", b"NOT_A_VALID_DICOM_HEADER_123456")
        code, out = run_cli(corrupt_zip)
        assert code != 0 and out["success"] is False and "Invalid or corrupt DICOM" in out["error"]

        # 4. Non-DICOM file (e.g. PNG/text)
        nondcm_zip = tdir / "nondcm.zip"
        with zipfile.ZipFile(nondcm_zip, "w") as zf:
            zf.writestr("notes.txt", b"hello world")
        code, out = run_cli(nondcm_zip)
        assert code != 0 and out["success"] is False and "Invalid or corrupt DICOM" in out["error"]

        # 5. Unsafe zip path traversal
        unsafe_zip = tdir / "unsafe.zip"
        with zipfile.ZipFile(unsafe_zip, "w") as zf:
            zf.write(sample_dcm, arcname="../evil.dcm")
        code, out = run_cli(unsafe_zip)
        assert code != 0 and out["success"] is False and "Unsafe zip entry path" in out["error"]

        # 6. Missing InstanceNumber, Duplicate InstanceNumber, MONOCHROME1, Multi-frame
        ds_no_inst = pydicom.dcmread(sample_dcm)
        del ds_no_inst.InstanceNumber
        try:
            preprocess_dicom_series([ds_no_inst])
            raise AssertionError("Expected ValueError for missing InstanceNumber")
        except ValueError as e:
            assert "InstanceNumber" in str(e)

        ds_dup1 = pydicom.dcmread(sample_dcm)
        ds_dup2 = pydicom.dcmread(sample_dcm)
        ds_dup1.InstanceNumber = 1
        ds_dup2.InstanceNumber = 1
        try:
            preprocess_dicom_series([ds_dup1, ds_dup2])
            raise AssertionError("Expected ValueError for duplicate InstanceNumber")
        except ValueError as e:
            assert "Duplicate InstanceNumber" in str(e)

        ds_mono1 = pydicom.dcmread(sample_dcm)
        ds_mono1.PhotometricInterpretation = "MONOCHROME1"
        try:
            preprocess_dicom_series([ds_mono1])
            raise AssertionError("Expected ValueError for MONOCHROME1")
        except ValueError as e:
            assert "MONOCHROME1" in str(e)

        ds_mf = pydicom.dcmread(sample_dcm)
        ds_mf.NumberOfFrames = 2
        try:
            preprocess_dicom_series([ds_mf])
            raise AssertionError("Expected ValueError for multi-frame")
        except ValueError as e:
            assert "Multi-frame" in str(e)

        # 7. Mixed study: 1 valid series + 1 rejected series -> entire study fails naming rejected series
        bad_series_uid = "1.2.3.4.5.999999"
        ds_bad = pydicom.dcmread(sample_dcm)
        ds_bad.SeriesInstanceUID = bad_series_uid
        ds_bad.PhotometricInterpretation = "MONOCHROME1"
        bad_dcm_path = tdir / "bad_mono1.dcm"
        ds_bad.save_as(bad_dcm_path)

        mixed_zip = tdir / "mixed.zip"
        with zipfile.ZipFile(mixed_zip, "w") as zf:
            for p in sorted((TEST_DIR / s1).glob("*.dcm")):
                zf.write(p, arcname=f"good/{p.name}")
            zf.write(bad_dcm_path, arcname="bad/bad_mono1.dcm")

        code, out = run_cli(mixed_zip)
        assert code != 0 and out["success"] is False
        assert bad_series_uid in out["error"] and "MONOCHROME1" in out["error"], f"Got: {out}"

    print("[PASS] All error, rejection, and zip-security cases")


if __name__ == "__main__":
    test_full_study_zip_parity()
    test_error_and_security_cases()
    print("ALL PHASE 6 TESTS PASSED.")
