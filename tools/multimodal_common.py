"""Shared 8-class image+metadata fusion inference for the fusion tools.

The vendored `models/multimodal/arch.py` is reused unchanged, but the
classifier head is rebuilt with eight outputs and the checkpoint stores
its own class order. ISIC2019 metadata records a coarse anatomical site
("anterior torso", "head/neck", ...), while the vendored encoder expects
HAM10000 site names, so `normalize_site` translates between them.

Weights: models/multimodal-8class/best.pt, rebuilt by
`tools/train_extra.py --target multimodal`.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent.parent
ARCH_PATH = BASE_DIR / "models" / "multimodal" / "arch.py"
MODEL_DIR = BASE_DIR / "models" / "multimodal-8class"
INPUT_SIZE = 224

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.confidence import env_entropy_threshold  # noqa: E402
from control.confidence import evaluate as entropy_gate  # noqa: E402
from control.schemas import HAM10000_CLASSES  # noqa: E402
from control.vram import check as vram_check  # noqa: E402

CLASSES = list(HAM10000_CLASSES)

# ISIC2019 coarse site -> vendored HAM10000 encoder category. Merging the
# torso sites is lossless at this granularity: the encoder has one "trunk"
# slot. Head/neck is mapped to "neck" (the encoder has no head category).
SITE_MAP = {
    "anterior torso": "trunk",
    "posterior torso": "trunk",
    "lateral torso": "trunk",
    "trunk": "trunk",
    "lower extremity": "lower extremity",
    "upper extremity": "upper extremity",
    "head/neck": "neck",
    "neck": "neck",
    "palms/soles": "acral",
    "acral": "acral",
    "oral/genital": "genital",
    "genital": "genital",
    "face": "face",
    "scalp": "scalp",
    "ear": "ear",
    "hand": "hand",
    "foot": "foot",
    "chest": "chest",
    "abdomen": "abdomen",
    "back": "back",
}

PREPROCESS = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def load_arch():
    spec = importlib.util.spec_from_file_location("mm_arch_shared",
                                                  ARCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_site(value: object) -> str | None:
    if value is None:
        return None
    key = str(value).strip().lower()
    return SITE_MAP.get(key)


def load_metadata(root: Path = BASE_DIR) -> dict[str, dict]:
    """age/sex/normalized site per image stem from the ISIC2019 table."""
    path = (root / "dataset" / "ISIC2019_full"
            / "ISIC_2019_Training_Metadata.csv")
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                age = float(row.get("age_approx") or "")
            except ValueError:
                age = None
            out[row["image"]] = {
                "age": age,
                "sex": (row.get("sex") or "").lower() or None,
                "localization": normalize_site(
                    row.get("anatom_site_general")),
            }
    return out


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


def load_model(device: torch.device, model_dir: Path = MODEL_DIR):
    """Returns (model, arch_module, classes, size)."""
    checkpoint = torch.load(str(model_dir / "best.pt"),
                            map_location=device, weights_only=False)
    classes = list(checkpoint.get("classes", CLASSES))
    meta_dim = int(checkpoint.get("meta_dim", 19))
    arch = load_arch()
    model = arch.CrossAttentionFusionModel(meta_dim=meta_dim,
                                           num_classes=len(classes))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, arch, classes, int(checkpoint.get("size", INPUT_SIZE))


def probabilities(image_path: str, metadata: dict | None = None,
                  device: torch.device | None = None,
                  model_dir: Path = MODEL_DIR,
                  temperature: float | None = None,
                  melanoma_bias: float | None = None) -> dict[str, float]:
    """Class distribution in-process (ensemble members, calibration fits)."""
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    metadata = metadata or {}
    if temperature is None or melanoma_bias is None:
        fitted_t, fitted_bias, _ = calibration_for(model_dir)
        temperature = fitted_t if temperature is None else temperature
        melanoma_bias = (fitted_bias if melanoma_bias is None
                         else melanoma_bias)
    model, arch, classes, size = load_model(device, model_dir)
    try:
        image = ImageOps.exif_transpose(
            Image.open(image_path)).convert("RGB")
        inputs = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])(image).unsqueeze(0).to(device)
        meta = arch.encode_metadata(
            age=metadata.get("age"),
            sex=metadata.get("sex"),
            localization=normalize_site(metadata.get("localization")),
        ).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(inputs, meta)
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

    if not (MODEL_DIR / "best.pt").exists():
        return fail(
            "8-class multimodal weights missing at "
            f"{MODEL_DIR / 'best.pt'}; run tools/train_extra.py "
            "--target multimodal")

    ok, reason = vram_check(vram_gb)
    if not ok:
        return fail(f"VRAM guard: {reason}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vram_before = (torch.cuda.memory_allocated(device)
                   if device.type == "cuda" else 0)
    model = None
    try:
        model, arch, classes, size = load_model(device)
        temperature, bias, source = calibration_for()
        if args.temperature is not None:
            temperature, source = args.temperature, "override"
        if args.melanoma_bias is not None:
            bias = args.melanoma_bias

        image = ImageOps.exif_transpose(
            Image.open(args.image_path)).convert("RGB")
        inputs = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])(image).unsqueeze(0).to(device)
        meta = arch.encode_metadata(
            age=metadata.get("age"),
            sex=metadata.get("sex"),
            localization=normalize_site(metadata.get("localization")),
        ).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(inputs, meta)
            logits[0, classes.index("Melanoma")] += bias
            probs = torch.softmax(logits / temperature, dim=1)[0]

        dist = {classes[i]: float(probs[i]) for i in range(len(classes))}
        gate = entropy_gate(dist, entropy_threshold=env_entropy_threshold())
        print(json.dumps({
            "status": "success",
            "tool": tool_name,
            "model_tier": tier,
            "model_executed": "isic2019_cross_attention_fusion_8class",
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
