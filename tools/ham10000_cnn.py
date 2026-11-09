"""Fast tier: compact CNN retrained on all eight ISIC2019 classes.

Replaces the vendored 28x28 HAM10000 checkpoint, which had no SCC output
(HAM10000 does not contain SCC). Weights:
models/derm-cnn-8class/best.pt, rebuilt by
`tools/train_extra.py --target fast`. Shares the checkpoint with the
skin-lesion-fast tier.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.fast_cnn_common import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(
        tool_name="ham10000-cnn",
        tier="tier1_fast",
        vram_gb=1.0,
        description="Compact ISIC2019 8-class classifier (incl. SCC).",
    ))
