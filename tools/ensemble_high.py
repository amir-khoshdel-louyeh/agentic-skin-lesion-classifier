"""High tier: 8-class fast-CNN + multimodal fusion ensemble.

Both members are local ISIC2019 fine-tunes over all eight diagnoses
(SCC included), so the averaged distribution covers the full taxonomy.
Members run SEQUENTIALLY (load -> infer -> release each). The verdict is
gated by closed-set entropy (control/confidence.py); a gated or
disagreeing result carries uncertainty_flags, which forces
"suspicious — refer" in control/decide.py by design.

Weights: models/derm-cnn-8class/best.pt and
models/multimodal-8class/best.pt (both git-ignored, rebuilt by
tools/train_extra.py).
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

ensure_runtime(("torch", "PIL"))

from control.confidence import env_entropy_threshold  # noqa: E402
from control.confidence import evaluate as entropy_gate  # noqa: E402
from control.schemas import HAM10000_CLASSES  # noqa: E402
from tools.fast_cnn_common import MODEL_DIR as CNN_DIR  # noqa: E402
from tools.fast_cnn_common import probabilities as cnn_probabilities  # noqa: E402
from tools.multimodal_common import MODEL_DIR as MM_DIR  # noqa: E402
from tools.multimodal_common import probabilities as mm_probabilities  # noqa: E402

VRAM_BUDGET_BYTES = 2 * 1024**3


def fail(message: str) -> int:
    print(json.dumps({"status": "error", "message": message}))
    return 1


def main(tool_name: str = "ensemble-high", tier: str = "tier3_high",
         description: str = "8-class CNN+multimodal ensemble.") -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", dest="image_path", required=True)
    parser.add_argument("--metadata", dest="metadata", required=False)
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        return fail(f"Image not found: {args.image_path}")
    for label, path in (("fast-CNN", CNN_DIR / "best.pt"),
                        ("multimodal", MM_DIR / "best.pt")):
        if not path.exists():
            return fail(f"{label} 8-class weights missing at {path}; "
                        "run tools/train_extra.py")
    metadata: dict = {}
    if args.metadata:
        try:
            metadata = json.loads(args.metadata)
        except json.JSONDecodeError:
            return fail("Invalid metadata JSON.")

    from control.vram import check as vram_check  # noqa: E402

    vram_ok, vram_reason = vram_check(2.0)
    if not vram_ok:
        return fail(f"VRAM guard: {vram_reason}")

    try:
        import torch
    except ImportError:
        return fail("torch is not installed.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_before = (torch.cuda.memory_allocated(device)
                   if device.type == "cuda" else 0)
    try:
        # Sequential: member A fully released before B loads.
        dist_a = cnn_probabilities(args.image_path, device)
        dist_b = mm_probabilities(args.image_path, metadata, device)
        classes = list(HAM10000_CLASSES)
        avg = {c: round((dist_a.get(c, 0.0) + dist_b.get(c, 0.0)) / 2.0, 4)
               for c in classes}
        gate = entropy_gate(avg, entropy_threshold=env_entropy_threshold())
        top_a = max(dist_a, key=dist_a.get)
        top_b = max(dist_b, key=dist_b.get)
        members_agree = top_a == top_b
        flags = list(gate["uncertainty_flags"])
        if not members_agree and "disagreement" not in flags:
            flags.append("disagreement")
        print(json.dumps({
            "status": "success",
            "tool": tool_name,
            "model_tier": tier,
            "model_executed": "mean_fastcnn_multimodal_8class",
            "predicted_class_index": classes.index(gate["top_class"]),
            "disease_name": gate["top_class"],
            "confidence_score": gate["confidence"],
            "class_probabilities": {k: round(v, 6)
                                    for k, v in sorted(avg.items())},
            "entropy": gate["entropy"],
            "entropy_threshold": env_entropy_threshold(),
            "members": {
                "ham10000-cnn": {"class": top_a,
                                 "confidence": round(dist_a[top_a], 4)},
                "multimodal-fusion": {"class": top_b,
                                      "confidence": round(dist_b[top_b], 4)},
                "agree": members_agree,
            },
            "uncertainty_flags": flags,
            "metadata": metadata,
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI must report, not crash
        return fail(f"Execution failed: {exc}")
    finally:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            if torch.cuda.memory_allocated(device) - vram_before > VRAM_BUDGET_BYTES:
                print(json.dumps({"status": "warning",
                                  "message": "VRAM budget exceeded."}),
                      file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
