"""The gate's blur cutoff comes from the dataset, not a hard-coded guess."""

import json

import tools.quality_gate as gate
from orchestrator import quality_evidence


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


def test_agents_are_told_the_verdict_not_the_threshold():
    """A sharp image must not be described in terms an agent can invert.

    The Quality agent read blur_variance=124.62 against blur_threshold=10.02
    as failing and flagged sharp images all sweep long.
    """
    passed = quality_evidence({
        "passed": True, "flags": [],
        "metrics": {"blur_variance": 124.62, "blur_threshold": 10.02,
                    "mean_brightness": 181.19},
    })

    assert "verdict=PASS" in passed
    assert "blur_threshold" not in passed
    assert "124.62" in passed


def test_gate_failure_names_its_flags():
    failed = quality_evidence({"passed": False, "flags": ["blurry", "clipped"],
                               "metrics": {"blur_variance": 3.1}})

    assert "verdict=FAIL (blurry, clipped)" in failed


def test_tool_output_hides_the_cutoff_from_agents():
    """The Quality role runs the gate itself; it must not see the bar."""
    shown = gate.agent_view({
        "status": "success", "quality_pass": True, "uncertainty_flags": [],
        "metrics": {"blur_variance": 124.62, "blur_threshold": 10.02},
    })

    assert shown["verdict"] == "pass"
    assert "blur_threshold" not in shown["metrics"]
    assert shown["metrics"]["blur_variance"] == 124.62


def test_control_record_keeps_the_cutoff(monkeypatch):
    """Control re-adds it after the subprocess, so the audit stays complete."""
    import control.guard as guard

    class Payload:
        status = "success"
        quality_pass = True
        metrics = {"blur_variance": 124.62}
        uncertainty_flags = []
        message = ""

    class Proc:
        returncode = 0
        stdout = "{}"
        stderr = ""

    monkeypatch.setattr(guard.subprocess, "run",
                        lambda *a, **k: Proc())
    monkeypatch.setattr(guard, "parse_tool_json", lambda _s: Payload())
    monkeypatch.setattr("control.vram.unload_ollama", lambda: False)

    out = guard.run_guard("case.jpg")

    assert out["passed"] is True
    assert out["metrics"]["blur_threshold"] > 0
