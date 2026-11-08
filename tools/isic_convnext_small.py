"""ConvNeXt-Small fine-tuned locally on ISIC2019 (all 8 classes, incl. SCC).

Weights: models/isic-convnext-small/best.pt, built by tools/train_isic.py
from the torchvision ImageNet-1K ConvNeXt-Small initialization on the
train split of control.eval.split_for_training. No API, no LLM. Uniform
JSON contract; sensitivity calibration (melanoma logit bias + temperature)
comes from models/isic-convnext-small/calibration.json.
"""

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.isic_common import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(
        tool_name="isic-convnext-small",
        model_dir_name="isic-convnext-small",
        tier="tier3_high",
        vram_gb=2.5,
        description="ConvNeXt-Small ISIC2019 8-class classifier (incl. SCC).",
    ))
