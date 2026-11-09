"""High tier: 8-class fast-CNN + multimodal fusion ensemble.

Both members are local ISIC2019 8-class models (SCC included). Their
averaged distribution is temperature-scaled with
`models/ensemble-high/calibration.json`, fitted by
`tools/fit_temperature.py` on the calibration split, so the high tier has
its own ECE and melanoma-sensitivity control instead of inheriting the
scale of either member. Members run SEQUENTIALLY (load -> infer -> release
each). The verdict is gated by closed-set entropy
(control/confidence.py); a gated or disagreeing result carries
uncertainty_flags, which forces "suspicious — refer" in control/decide.py
by design.

Weights: models/derm-cnn-8class/best.pt,
models/multimodal-8class/best.pt and models/isic-convnext-tiny/best.pt
(the frozen fusion backbone). All git-ignored; rebuilt by
tools/train_extra.py and tools/train_isic.py.
"""

import argparse
import json
import math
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
ENSEMBLE_DIR = BASE_DIR / "models" / "ensemble-high"


def calibration_for(model_dir: Path = ENSEMBLE_DIR) -> tuple[float, float, str]:
    """Fitted (temperature, melanoma bias) for the averaged distribution."""
    path = model_dir / "calibration.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            temperature = float(payload.get("temperature", 1.0))
            bias = float(payload.get("melanoma_logit_bias", 0.0))
            if temperature > 0:
                return temperature, bias, "calibration.json"
        except (OSError, ValueError, TypeError):
            pass
    return 1.0, 0.0, "default"


def fail(message: str) -> int:
    print(json.dumps({"status": "error", "message": message}))
    return 1


def member_distributions(image_path: str, metadata: dict | None = None,
                         device=None) -> dict[str, dict[str, float]]:
    """Calibrated per-member class distributions (sequential loads)."""
    device = device or _device()
    metadata = metadata or {}
    return {
        "ham10000-cnn": cnn_probabilities(image_path, device),
        "multimodal-fusion": mm_probabilities(image_path, metadata, device),
    }


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def combine(dists: dict[str, dict[str, float]], temperature: float = 1.0,
            melanoma_bias: float = 0.0) -> dict[str, float]:
    """Probability mean, then ensemble temperature + melanoma bias."""
    classes = list(HAM10000_CLASSES)
    count = max(len(dists), 1)
    avg = {c: sum(d.get(c, 0.0) for d in dists.values()) / count
           for c in classes}
    mel = classes.index("Melanoma")
    logits = [math.log(max(avg[c], 1e-12)) for c in classes]
    logits[mel] += melanoma_bias
    scaled = [value / max(temperature, 1e-6) for value in logits]
    top = max(scaled)
    norm = top + math.log(sum(math.exp(v - top) for v in scaled))
    return {c: math.exp(scaled[i] - norm) for i, c in enumerate(classes)}


def probabilities(image_path: str, metadata: dict | None = None,
                  device=None, temperature: float | None = None,
                  melanoma_bias: float | None = None) -> dict[str, float]:
    """Class distribution in-process (high-tier calibration fits)."""
    if temperature is None or melanoma_bias is None:
        fitted_t, fitted_bias, _ = calibration_for()
        temperature = fitted_t if temperature is None else temperature
        melanoma_bias = (fitted_bias if melanoma_bias is None
                         else melanoma_bias)
    return combine(member_distributions(image_path, metadata, device),
                   temperature, melanoma_bias)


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

    device = _device()
    vram_before = (torch.cuda.memory_allocated(device)
                   if device.type == "cuda" else 0)
    try:
        dists = member_distributions(args.image_path, metadata, device)
        temperature, bias, source = calibration_for()
        avg = combine(dists, temperature, bias)
        classes = list(HAM10000_CLASSES)
        gate = entropy_gate(avg, entropy_threshold=env_entropy_threshold())
        top_a = max(dists["ham10000-cnn"], key=dists["ham10000-cnn"].get)
        top_b = max(dists["multimodal-fusion"],
                    key=dists["multimodal-fusion"].get)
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
            "temperature": temperature,
            "melanoma_logit_bias": bias,
            "temperature_source": source,
            "members": {
                "ham10000-cnn": {
                    "class": top_a,
                    "confidence": round(dists["ham10000-cnn"][top_a], 4)},
                "multimodal-fusion": {
                    "class": top_b,
                    "confidence": round(dists["multimodal-fusion"][top_b], 4)},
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
