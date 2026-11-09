"""Multimodal fusion mid tier, retrained on all eight ISIC2019 classes.

Reuses the vendored cross-attention architecture unchanged, with an
eight-output head and a local checkpoint (models/multimodal-8class). The
old HAM10000 fusion model had no SCC output. ISIC2019's coarse anatomy
field is translated to the encoder's site vocabulary by
tools/multimodal_common.normalize_site; missing metadata degrades to the
encoder's own neutral encoding.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.multimodal_common import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(
        tool_name="multimodal-fusion",
        tier="tier2_mid",
        vram_gb=1.0,
        description="Image+metadata fusion ISIC2019 8-class classifier.",
    ))
