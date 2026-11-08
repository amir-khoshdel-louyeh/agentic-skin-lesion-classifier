"""EfficientNet-B0 mid tier, retrained on all eight ISIC2019 classes.

The vendored DermAI HAM10000 checkpoint only knew seven classes: HAM10000
contains no SCC, so it could never cover the taxonomy. This tool now
serves a local EfficientNet-B0 fine-tune built by
`tools/train_isic.py --arch efficientnet_b0` on the same disjoint split
as the other ISIC models. Checkpoint: models/dermai-b0-8class/best.pt.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.isic_common import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(
        tool_name="dermai-b0",
        model_dir_name="dermai-b0-8class",
        tier="tier2_mid",
        vram_gb=1.5,
        description="EfficientNet-B0 ISIC2019 8-class classifier (incl. SCC).",
    ))
