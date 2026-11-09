"""Shared 8-class fast-tier CNN (tier1) for the legacy triage tools.

Replaces the vendored 28x28, 7-output SkinCNN. The backbone is
MobileNetV3-Large (ImageNet-initialized, ~4.2M parameters) served at
160px: still CPU-friendly, but pretrained features keep it from
collapsing the way a from-scratch 64px CNN did on the weighted loss, and
the extra capacity clears the pool's accuracy floor. It
covers all eight ISIC2019 diagnoses (SCC included) and emits the same JSON
contract as the ISIC fine-tunes: full class distribution, entropy gate,
temperature and melanoma bias from models/derm-cnn-8class/calibration.json.

Weights are git-ignored; `tools/train_extra.py --target fast` rebuilds
models/derm-cnn-8class/best.pt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.confidence import env_entropy_threshold  # noqa: E402
from control.confidence import evaluate as entropy_gate  # noqa: E402
from control.schemas import HAM10000_CLASSES  # noqa: E402
from control.vram import check as vram_check  # noqa: E402

CLASSES = list(HAM10000_CLASSES)
MODEL_DIR = BASE_DIR / "models" / "derm-cnn-8class"
INPUT_SIZE = 160


class FastCNN(nn.Module):
    """MobileNetV3-Large with an 8-output head.

    `pretrained=True` is only used by the trainer; inference builds the
    bare architecture and loads the local checkpoint, so serving never
    touches the network or the torchvision cache.
    """

    def __init__(self, num_classes: int = len(CLASSES),
                 pretrained: bool = False):
        super().__init__()
        weights = (models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
                   if pretrained else None)
        net = models.mobilenet_v3_large(weights=weights)
        net.classifier[3] = nn.Linear(net.classifier[3].in_features,
                                      num_classes)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def eval_transform(size: int = INPUT_SIZE):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])


def calibration_for(model_dir: Path = MODEL_DIR) -> tuple[float, float, str]:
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


def load_model(device: torch.device, model_dir: Path = MODEL_DIR
               ) -> tuple[FastCNN, list[str], int]:
    checkpoint = torch.load(str(model_dir / "best.pt"), map_location=device,
                            weights_only=False)
    classes = list(checkpoint.get("classes", CLASSES))
    model = FastCNN(len(classes))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, classes, int(checkpoint.get("size", INPUT_SIZE))


def probabilities(image_path: str, device: torch.device | None = None,
                  model_dir: Path = MODEL_DIR,
                  temperature: float | None = None,
                  melanoma_bias: float | None = None) -> dict[str, float]:
    """Class distribution in-process (ensemble members, calibration fits)."""
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    if temperature is None or melanoma_bias is None:
        fitted_t, fitted_bias, _ = calibration_for(model_dir)
        temperature = fitted_t if temperature is None else temperature
        melanoma_bias = (fitted_bias if melanoma_bias is None
                         else melanoma_bias)
    model, classes, size = load_model(device, model_dir)
    try:
        image = ImageOps.exif_transpose(
            Image.open(image_path)).convert("RGB")
        inputs = eval_transform(size)(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(inputs)
            logits[0, classes.index("Melanoma")] += melanoma_bias
            probs = torch.softmax(logits / temperature, dim=1)[0]
        return {classes[i]: float(probs[i]) for i in range(len(classes))}
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def fail(message: str) -> int:
    print(json.dumps({"status": "error", "message": message}))
    return 1


def main(tool_name: str, tier: str, vram_gb: float,
         description: str) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", dest="image_path", required=True)
    parser.add_argument("--metadata", dest="metadata", required=False)
    parser.add_argument("--temperature", type=float, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--melanoma-bias", type=float, default=None,
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        return fail(f"Image not found: {args.image_path}")
    metadata: dict = {}
    if args.metadata:
        try:
            metadata = json.loads(args.metadata)
        except json.JSONDecodeError:
            return fail("Invalid metadata JSON.")

    checkpoint_path = MODEL_DIR / "best.pt"
    if not checkpoint_path.exists():
        return fail(
            "Fast-tier 8-class weights missing at "
            f"{checkpoint_path}; run tools/train_extra.py --target fast")

    ok, reason = vram_check(vram_gb)
    if not ok:
        return fail(f"VRAM guard: {reason}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_before = (torch.cuda.memory_allocated(device)
                   if device.type == "cuda" else 0)
    model = None
    try:
        model, classes, size = load_model(device)

        temperature, bias, source = calibration_for()
        if args.temperature is not None:
            temperature, source = args.temperature, "override"
        if args.melanoma_bias is not None:
            bias = args.melanoma_bias

        image = ImageOps.exif_transpose(
            Image.open(args.image_path)).convert("RGB")
        inputs = eval_transform(size)(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(inputs)
            logits[0, classes.index("Melanoma")] += bias
            probs = torch.softmax(logits / temperature, dim=1)[0]

        dist = {classes[i]: float(probs[i]) for i in range(len(classes))}
        gate = entropy_gate(dist, entropy_threshold=env_entropy_threshold())
        print(json.dumps({
            "status": "success",
            "tool": tool_name,
            "model_tier": tier,
            "model_executed": "isic2019_fastcnn_8class",
            "predicted_class_index": classes.index(gate["top_class"]),
            "disease_name": gate["top_class"],
            "confidence_score": gate["confidence"],
            "class_probabilities": {k: round(v, 6)
                                    for k, v in sorted(dist.items())},
            "entropy": gate["entropy"],
            "entropy_threshold": env_entropy_threshold(),
            "temperature": temperature,
            "melanoma_logit_bias": bias,
            "temperature_source": source,
            "uncertainty_flags": list(gate["uncertainty_flags"]),
            "metadata": metadata,
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI must report, not crash
        return fail(f"Execution failed: {exc}")
    finally:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
            if torch.cuda.memory_allocated(device) - vram_before > int(
                    vram_gb * 1024**3):
                print(json.dumps({"status": "warning",
                                  "message": "VRAM budget exceeded."}),
                      file=sys.stderr)
