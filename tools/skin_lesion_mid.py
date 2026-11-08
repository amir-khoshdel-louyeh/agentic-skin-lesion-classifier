"""Mid tier: EfficientNet-B0 retrained on all eight ISIC2019 classes.

Shares the local 8-class checkpoint with tools/dermai_b0.py
(models/dermai-b0-8class/best.pt), so the two mid-tier names cannot
drift apart. Rebuilt by `tools/train_isic.py --arch efficientnet_b0`.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.isic_common import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(
        tool_name="skin-lesion-mid",
        model_dir_name="dermai-b0-8class",
        tier="tier2_mid",
        vram_gb=1.5,
        description="EfficientNet-B0 ISIC2019 8-class classifier (incl. SCC).",
    ))
