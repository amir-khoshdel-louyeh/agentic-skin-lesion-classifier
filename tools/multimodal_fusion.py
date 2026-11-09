"""Multimodal fusion mid tier: frozen ConvNeXt-Tiny + metadata MLP.

The image encoder is the ISIC-fine-tuned ConvNeXt-Tiny served frozen; its
768-dim pooled features are concatenated with the 19-dim clinical
metadata vector and classified by a lightweight MLP head
(models/multimodal-8class). The from-scratch cross-attention model it
replaced scored 0.3833 held-out accuracy. ISIC2019's coarse anatomy field
is translated to the encoder's site vocabulary by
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
