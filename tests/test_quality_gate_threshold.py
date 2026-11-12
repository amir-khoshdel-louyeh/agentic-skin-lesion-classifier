"""The gate's blur cutoff comes from the dataset, not a hard-coded guess."""

import json

import tools.quality_gate as gate


def test_missing_calibration_falls_back_to_the_legacy_constant(tmp_path,
                                                              monkeypatch):
    monkeypatch.setattr(gate, "CALIBRATION_PATH", tmp_path / "missing.json")

    assert gate.calibrated_blur_threshold() == gate.BLUR_THRESHOLD


def test_invalid_calibration_is_ignored(tmp_path, monkeypatch):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"blur_threshold": -3}))
    monkeypatch.setattr(gate, "CALIBRATION_PATH", path)

    assert gate.calibrated_blur_threshold() == gate.BLUR_THRESHOLD


def test_calibrated_value_is_used(tmp_path, monkeypatch):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"blur_threshold": 12.5}))
    monkeypatch.setattr(gate, "CALIBRATION_PATH", path)

    assert gate.calibrated_blur_threshold() == 12.5


def test_shipped_calibration_is_below_the_legacy_cutoff():
    """60.0 flagged 78.6% of the test split; the fitted value must not."""
    assert 0 < gate.calibrated_blur_threshold() < gate.BLUR_THRESHOLD
