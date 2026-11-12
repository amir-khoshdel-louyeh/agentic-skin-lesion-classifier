"""Calibrate the quality gate's blur cutoff on the dataset's own distribution.

The gate shipped with `BLUR_THRESHOLD = 60.0`, which was tuned on sharp
clinical photographs. Measured on the ISIC2019 challenge test set that
cutoff flags 78.6% of images as blurry (median Laplacian variance 29.7), so
almost every round was bound to "suspicious" before any model voted — the
quality flag, not the evidence, decided the outcome.

A fixed cutoff cannot work across datasets with different sensors, lighting
and zoom. This script measures the split and sets the cutoff at a target
flag rate (the blurriest N% of images), which is a property of the data
rather than of a camera. Output feeds `tools/quality_gate.py` through
`calibration/quality_gate.json`.

Usage:
  .venv/bin/python tools/calibrate_quality_gate.py --target-flag-rate 0.05
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_IMAGES = (ROOT_DIR / "dataset" / "ISIC2019_challenge_test"
                  / "ISIC_2019_Test_Input")
OUT_PATH = ROOT_DIR / "calibration" / "quality_gate.json"


def blur_variances(directory: Path) -> list[float]:
    values: list[float] = []
    for path in sorted(directory.glob("*.jpg")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the quality gate's blur cutoff to a target flag rate.")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES,
                        help="Directory of .jpg images to measure")
    parser.add_argument("--target-flag-rate", type=float, default=0.05,
                        help="Fraction of images that should be flagged blurry")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args(argv)

    if not 0.0 < args.target_flag_rate < 0.5:
        raise SystemExit("--target-flag-rate must be in (0, 0.5)")
    if not args.images.is_dir():
        raise SystemExit(f"image directory not found: {args.images}")

    started = time.perf_counter()
    values = blur_variances(args.images)
    if len(values) < 50:
        raise SystemExit(f"only {len(values)} readable images; need at least 50")
    array = np.asarray(values, dtype=float)
    percentile = args.target_flag_rate * 100.0
    threshold = float(np.percentile(array, percentile))
    achieved = float((array < threshold).mean())

    payload = {
        "blur_threshold": round(threshold, 2),
        "target_flag_rate": args.target_flag_rate,
        "achieved_flag_rate": round(achieved, 4),
        "n": len(values),
        "percentiles": {f"p{int(p)}": round(float(np.percentile(array, p)), 2)
                        for p in (1, 5, 10, 25, 50, 75, 95)},
        "median": round(float(np.median(array)), 2),
        "legacy_threshold": 60.0,
        "legacy_flag_rate": round(float((array < 60.0).mean()), 4),
        "split": args.images.name,
        "source": ("tools/calibrate_quality_gate.py: blur cutoff at the "
                   f"{percentile:.0f}th percentile of Laplacian variance"),
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"scanned {len(values)} images in {time.perf_counter() - started:.1f}s")
    print("  percentiles: " + ", ".join(
        f"{k}={v}" for k, v in payload["percentiles"].items()))
    print(f"  legacy 60.0 flagged {payload['legacy_flag_rate']:.1%} of images")
    print(f"  calibrated cutoff {payload['blur_threshold']} flags "
          f"{payload['achieved_flag_rate']:.1%}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
