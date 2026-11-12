"""Vote weights from measured tool accuracy.

The referee counts every tool equally, but the calibration split shows a
23-point accuracy spread inside the pool: multimodal_fusion 0.838 versus
isic_efficientnet_b4 0.654. Equal weight lets the weakest tool's malignancy
vote carry as much as the strongest tool's benign vote, which is exactly
how a benign case reaches a malignant share of 0.68.

Weights are control-owned and come from `calibration/<tool>.json` (written
by `tools/calibrate.py`, n=240 per tool), never from agent text. They scale
a vote; they cannot invent evidence — a tool still counts only with a
receipt, and the malignant-share threshold stays the calibrated one. A tool
with no calibration keeps a neutral weight rather than being silenced.
"""

from __future__ import annotations

import json
from pathlib import Path

from control.paths import ROOT_DIR

CALIBRATION_DIR = ROOT_DIR / "calibration"

# Accuracy is used directly as the weight, floored so a weak-but-valid tool
# still contributes and capped so one strong tool cannot outvote the pool.
MIN_WEIGHT = 0.5
MAX_WEIGHT = 1.0
DEFAULT_ACCURACY = 0.70
SKIP_FILES = {"triage.json"}


def canonical(tool: str) -> str:
    """Tool name with one separator (calibration files use dashes)."""
    return (tool or "").strip().replace("-", "_")


def load_accuracies(calibration_dir: Path | str | None = None
                    ) -> dict[str, float]:
    """Measured accuracy per tool from the calibration artifacts."""
    directory = Path(calibration_dir) if calibration_dir is not None \
        else CALIBRATION_DIR
    accuracies: dict[str, float] = {}
    try:
        paths = sorted(directory.glob("*.json"))
    except OSError:
        return accuracies
    for path in paths:
        if path.name in SKIP_FILES:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            accuracy = float((payload.get("metrics") or {})["accuracy"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not 0.0 < accuracy <= 1.0:
            continue
        name = canonical(str(payload.get("tool") or path.stem))
        accuracies[name] = accuracy
    return accuracies


def weight_for(tool: str, accuracies: dict[str, float] | None = None) -> float:
    """Bounded accuracy weight for one tool name."""
    accuracies = load_accuracies() if accuracies is None else accuracies
    accuracy = accuracies.get(canonical(tool), DEFAULT_ACCURACY)
    return max(MIN_WEIGHT, min(MAX_WEIGHT, accuracy))


def vote_weights(accuracies: dict[str, float] | None = None) -> dict[str, float]:
    """Canonical tool name -> weight, for every calibrated tool."""
    accuracies = load_accuracies() if accuracies is None else accuracies
    return {tool: weight_for(tool, accuracies) for tool in accuracies}
