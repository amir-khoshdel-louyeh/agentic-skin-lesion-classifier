"""Segmentation metrics are parsed strictly and rendered for sessions."""

import json

import numpy as np

from control.router import format_segmentation_line, run_segmentation
from control.tooljson import parse_tool_json


class Proc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


PAYLOAD = {
    "status": "success",
    "tool": "lesion-segmentation",
    "model_tier": "support",
    "mask_iou_score": 0.88,
    "mask_path": "report/segmentation/case_mask.png",
    "metrics": {
        "width": 600,
        "height": 450,
        "mask_area_px": 56000,
        "area_fraction": 0.21,
        "touches_border": False,
        "bbox_x0": 0.2,
        "bbox_y0": 0.2,
        "bbox_x1": 0.7,
        "bbox_y1": 0.6,
        "compactness": 0.81,
        "solidity": 0.93,
        "border_index": 1.24,
        "centroid_dx": 0.01,
        "centroid_dy": -0.02,
    },
    "uncertainty_flags": ["irregular_border"],
}


def test_success_becomes_boundary_evidence():
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        return Proc(stdout=json.dumps(PAYLOAD))

    evidence = run_segmentation("case.jpg", runner=runner)

    assert len(calls) == 1
    assert evidence["available"] is True
    assert evidence["iou"] == 0.88
    assert evidence["metrics"]["area_fraction"] == 0.21
    assert evidence["flags"] == ["irregular_border"]
    assert evidence["mask_path"].endswith("case_mask.png")


def test_tool_error_message_survives_as_no_evidence():
    evidence = run_segmentation(
        "case.jpg",
        runner=lambda *args, **kwargs: Proc(
            returncode=1,
            stdout=json.dumps({
                "status": "error",
                "message": "MedSAM weights missing at: models/medsam-vit-base",
            }),
        ),
    )

    assert evidence["available"] is False
    assert evidence["flags"] == ["tool_failed"]
    assert "MedSAM weights missing" in evidence["error"]
    assert "unavailable" in format_segmentation_line(evidence)


def test_invalid_json_is_no_evidence():
    evidence = run_segmentation(
        "case.jpg", runner=lambda *args, **kwargs: Proc(stdout="not json"))

    assert evidence["available"] is False
    assert "invalid tool JSON" in evidence["error"]


def test_line_names_the_boundary_metrics():
    evidence = run_segmentation(
        "case.jpg", runner=lambda *args, **kwargs: Proc(
            stdout=json.dumps(PAYLOAD)))

    line = format_segmentation_line(evidence)

    assert line.startswith("segmentation: ")
    for token in ("iou=0.88", "area_fraction=0.21", "compactness=0.81",
                  "touches_border=false", "flags=irregular_border"):
        assert token in line


def test_tool_metrics_satisfy_the_strict_contract():
    """The tool's own output must parse; nested dicts used to fail it."""
    from tools.lesion_segmentation import mask_metrics

    for mask in (np.zeros((100, 100), dtype=bool),
                 np.pad(np.ones((40, 40), dtype=bool), 30)):
        metrics = mask_metrics(mask)
        payload = {
            "status": "success",
            "mask_iou_score": 0.8,
            "mask_path": "m.png",
            "metrics": metrics,
        }
        parsed = parse_tool_json(json.dumps(payload))
        assert parsed.metrics["area_fraction"] == metrics["area_fraction"]
        assert parsed.metrics["touches_border"] is metrics["touches_border"]
