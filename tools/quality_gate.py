"""Image quality gate (utility tier, no weights).

OpenCV checks: blur (Laplacian variance), exposure (brightness +
clipping), resolution. Flags unusable images BEFORE diagnosis so agents
can report "cannot assess" honestly instead of guessing.
"""

import argparse
import json
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from tools.runtime import ensure_runtime  # noqa: E402

ensure_runtime(("cv2", "numpy"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

MIN_SIDE_PX = 128
# Legacy absolute cutoff, kept as the fallback when no calibration exists.
BLUR_THRESHOLD = 60.0
BRIGHT_LO = 30.0
BRIGHT_HI = 225.0
CLIP_FRACTION = 0.25
CALIBRATION_PATH = BASE_DIR / "calibration" / "quality_gate.json"


def calibrated_blur_threshold(default: float = BLUR_THRESHOLD) -> float:
    """Blur cutoff from the calibration artifact, else the legacy constant.

    The legacy 60.0 was tuned on sharp clinical photographs and flags 78.6%
    of the ISIC challenge test split as blurry (median Laplacian variance
    29.7), which bound almost every round to "suspicious" before any model
    voted. The artifact sets the cutoff from the dataset's own distribution
    (`tools/calibrate_quality_gate.py`), so "blurry" means the blurriest
    few percent of the images the system actually sees.
    """
    try:
        payload = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        value = float(payload["blur_threshold"])
    except (OSError, ValueError, KeyError, TypeError):
        return default
    return value if value > 0 else default


def assess(image_path: str) -> dict:
    image = cv2.imread(image_path)
    if image is None:
        return {"status": "error", "message": f"Unreadable: {image_path}"}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_threshold = calibrated_blur_threshold()
    mean_bright = float(gray.mean())
    dark_frac = float((gray < 8).mean())
    bright_frac = float((gray > 247).mean())
    flags: list[str] = []
    if min(h, w) < MIN_SIDE_PX:
        flags.append("low_resolution")
    if blur < blur_threshold:
        flags.append("blurry")
    if not BRIGHT_LO <= mean_bright <= BRIGHT_HI:
        flags.append("bad_exposure")
    if dark_frac + bright_frac > CLIP_FRACTION:
        flags.append("clipped")
    return {
        "status": "success",
        "tool": "quality-gate",
        "model_tier": "utility",
        "model_executed": "opencv_quality_gate",
        "quality_pass": not flags,
        "metrics": {
            "width": w,
            "height": h,
            "blur_variance": round(blur, 2),
            "blur_threshold": round(blur_threshold, 2),
            "mean_brightness": round(mean_bright, 2),
            "clipped_fraction": round(dark_frac + bright_frac, 4),
        },
        "uncertainty_flags": flags,
    }


def agent_view(result: dict) -> dict:
    """The tool's JSON without the cutoff it is compared against.

    An agent handed both `blur_variance` and `blur_threshold` reads a
    sharp image (124.62 vs 10.02) as failing, which is how the Quality
    role reported "blurry" on images the gate had just passed, all sweep
    long. Pass/fail is the gate's own answer and it is stated explicitly;
    the cutoff itself stays in the control-side result.
    """
    if result.get("status") != "success":
        return result
    metrics = {k: v for k, v in (result.get("metrics") or {}).items()
               if k != "blur_threshold"}
    return {**result, "metrics": metrics,
            "verdict": "pass" if result.get("quality_pass") else "fail"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Image quality gate.")
    parser.add_argument("--image", dest="image_path", required=True)
    args = parser.parse_args()
    if not os.path.exists(args.image_path):
        print(json.dumps({"status": "error",
                           "message": f"Image not found: {args.image_path}"}))
        return 1
    print(json.dumps(agent_view(assess(args.image_path)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
