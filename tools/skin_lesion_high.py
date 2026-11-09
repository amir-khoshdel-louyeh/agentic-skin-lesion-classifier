"""High tier: 8-class fast-CNN + multimodal fusion ensemble.

Thin alias over tools/ensemble_high.py so the two high-tier names share
one implementation and cannot drift apart. Both members are 8-class
ISIC2019 models (SCC included); the averaged distribution is scaled by
models/ensemble-high/calibration.json and the verdict is entropy-gated.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.ensemble_high import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(
        tool_name="skin-lesion-high",
        tier="tier3_high",
        description="8-class CNN+multimodal ensemble (high tier).",
    ))
