"""Control-side preprocess fallback: accept only a gate-passing clean copy."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import control.manifest
from control.quality import control_side_clean


@pytest.fixture
def record(tmp_path, monkeypatch):
    """A case whose cleaned output lands in the test sandbox, not report/."""
    monkeypatch.setattr(control.manifest, "CLEANED_DIR",
                        str(tmp_path / "cleaned"))
    image = tmp_path / "case.jpg"
    image.write_bytes(b"image-bytes")
    return {"image_path": str(image)}


def _runner(returncode=0, stderr="", write=True):
    def run(cmd, timeout=300):
        if write:
            out = Path(cmd[cmd.index("--output") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"cleaned-bytes")
        return SimpleNamespace(returncode=returncode, stdout="{}",
                               stderr=stderr)
    return run


def _gate(passed, flags=()):
    def check(path):
        return {"passed": passed, "flags": list(flags), "metrics": {}}
    return check


def test_accepts_a_clean_copy_the_gate_passes(record):
    path, info = control_side_clean(
        record, {"passed": False, "flags": ["blurry"]},
        runner=_runner(), gate=_gate(True))

    assert path is not None and path.is_file()
    assert info["accepted"] is True and info["applied"] is True
    assert info["gate_before"] == {"passed": False, "flags": ["blurry"]}
    assert info["gate_after"]["passed"] is True
    assert info["exit_code"] == 0 and info["error"] == ""
    # Denoise is deliberately excluded: it measurably destroys sharpness.
    assert info["steps"] == "hair"
    assert info["duration_ms"] >= 0


def test_rejects_a_clean_copy_that_still_fails_the_gate(record):
    path, info = control_side_clean(
        record, {"passed": False, "flags": ["blurry"]},
        runner=_runner(), gate=_gate(False, ["blurry"]))

    assert path is None
    assert info["accepted"] is False and info["applied"] is False
    assert "still fails the gate" in info["error"]
    assert info["gate_after"]["passed"] is False


def test_reports_a_failed_preprocess_run(record):
    path, info = control_side_clean(
        record, {"passed": False, "flags": ["blurry"]},
        runner=_runner(returncode=1, stderr="cv2 exploded"), gate=_gate(True))

    assert path is None
    assert info["exit_code"] == 1
    assert "cv2 exploded" in info["error"]


def test_reports_success_without_an_output_file(record):
    path, info = control_side_clean(
        record, {"passed": False}, runner=_runner(write=False),
        gate=_gate(True))

    assert path is None
    assert "wrote no file" in info["error"]


def test_part_a_shows_the_fallback(record):
    from control.decide import build_report

    _path, info = control_side_clean(
        record, {"passed": False, "flags": ["blurry"]},
        runner=_runner(), gate=_gate(True))
    quality = {"verdict": "flagged", "reasons": ["blurry"],
               "cites": ["quality_gate: {}"], "cleaned_image": None,
               "control_preprocess": info}
    record.update({"metadata": {}, "truth": "Melanoma"})

    report = build_report(
        record, [],
        {"decision": "suspicious", "reason": "borderline",
         "rule": "borderline", "verdicts_counted": 0},
        quality=quality, include_part_b=False)

    assert "Preprocess (control fallback): applied" in report
    assert "gate before=False after=True" in report
    assert json.dumps(info["gate_after"])  # serialisable evidence
