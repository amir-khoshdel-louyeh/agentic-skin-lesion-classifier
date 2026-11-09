"""Fast tier: compact CNN retrained on all eight ISIC2019 classes.

Shares models/derm-cnn-8class/best.pt with tools/ham10000_cnn.py; the
vendored 28x28 HAM10000 weights are no longer used because they cannot
predict SCC. Rebuilt by `tools/train_extra.py --target fast`.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.fast_cnn_common import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(
        tool_name="skin-lesion-fast",
        tier="tier1_fast",
        vram_gb=1.0,
        description="Compact ISIC2019 8-class classifier (incl. SCC).",
    ))
