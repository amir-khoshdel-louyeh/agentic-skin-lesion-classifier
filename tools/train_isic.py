"""Local ISIC2019 fine-tuning for the diagnostic pool (no LLM, no API).

Build script, not a manifest tool: it produces `models/isic-<arch>/`
checkpoints that the thin wrappers (`tools/isic_*.py`) serve through the
uniform CLI contract. Trains on all eight ISIC2019 diagnoses (MEL, NV,
BCC, AK, BKL, DF, VASC, SCC), matching control.schemas. UNK is not a
diagnosis and is excluded.

Splits come from control.eval.split_for_training: held-out is never
touched, temperature fitting gets its own disjoint slice, and validation
drives checkpoint selection. ImageNet weights are the only pretraining.

Architectures: ImageNet-1K initialization from torchvision. The modern
backbones (convnext_tiny/small, swin_t) use TrivialAugmentWide, random
erasing and a 0.999 weight EMA; the original ResNet/EfficientNet/ViT
entries still train with the same pipeline for reproducibility.

Usage:
  .venv/bin/python tools/train_isic.py --arch convnext_tiny --epochs 12 \
      --size 288 --lr 2e-4 --melanoma-weight 2.0
  .venv/bin/python tools/train_isic.py --arch convnext_small --epochs 12 \
      --size 288 --lr 1.5e-4 --melanoma-weight 2.0
  .venv/bin/python tools/train_isic.py --arch efficientnet_b4 --epochs 4
  .venv/bin/python tools/train_isic.py --arch resnet50 --epochs 4
  .venv/bin/python tools/train_isic.py --arch vit_b_16 --epochs 4
  .venv/bin/python tools/train_isic.py --arch efficientnet_b0 --epochs 12 \
      --size 224 --scc-weight 1.5
"""

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.eval import image_path_for_stem, split_for_training  # noqa: E402
from control.schemas import HAM10000_CLASSES  # noqa: E402
from tools.isic_common import eval_transform  # noqa: E402

CLASSES = list(HAM10000_CLASSES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

ARCHS = {
    "efficientnet_b0": (models.efficientnet_b0, 64),
    "efficientnet_b3": (models.efficientnet_b3, 32),
    "efficientnet_b4": (models.efficientnet_b4, 32),
    "resnet50": (models.resnet50, 32),
    "vit_b_16": (models.vit_b_16, 24),
    "convnext_tiny": (models.convnext_tiny, 32),
    "convnext_small": (models.convnext_small, 16),
    "swin_t": (models.swin_t, 24),
}

# Architectures whose ImageNet initialization is a modern (2022+) recipe;
# these are the pretrained models the retrain tier uses to lift accuracy
# above the older ResNet/EfficientNet-B4 baselines.
MODERN_ARCHS = ("convnext_tiny", "convnext_small", "swin_t")

# bf16 convolution kernels on this card prefer NHWC. Measured fwd+bwd
# speedups on the RTX 5070 Laptop: EfficientNet-B0 1.57x, B4 1.56x,
# ResNet-50 1.36x, ConvNeXt-Tiny 1.08x, ConvNeXt-Small / Swin-T 1.00x.
# ViT-B/16 is GEMM-bound and measured 0.96x, so it stays contiguous.
# Weight layout does not change the saved state_dict, so checkpoints stay
# readable by the serving wrappers either way.
CHANNELS_LAST_ARCHS = ("efficientnet", "resnet", "convnext", "swin")


def uses_channels_last(arch: str) -> bool:
    return arch.startswith(CHANNELS_LAST_ARCHS)

# Output directories match the manifest/tool names (kebab-case), not the
# torchvision architecture identifiers.
ARCH_DIRS = {
    "efficientnet_b0": "dermai-b0-8class",
    "efficientnet_b3": "isic-efficientnet-b3",
    "efficientnet_b4": "isic-efficientnet-b4",
    "resnet50": "isic-resnet50",
    "vit_b_16": "isic-vit-b16",
    "convnext_tiny": "isic-convnext-tiny",
    "convnext_small": "isic-convnext-small",
    "swin_t": "isic-swin-t",
}


class SkinDataset(Dataset):
    def __init__(self, cases: list[tuple[str, str]], transform):
        self.cases = cases
        self.transform = transform

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, i: int):
        stem, label = self.cases[i]
        # Close the JPEG handle: 25k lazy opens per epoch otherwise pile up
        # file descriptors across the persistent worker processes.
        with Image.open(image_path_for_stem(stem)) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        return self.transform(image), CLASS_TO_IDX[label]


def build_model(arch: str, num_classes: int = len(CLASSES)) -> nn.Module:
    factory, _ = ARCHS[arch]
    model = factory(weights="IMAGENET1K_V1")
    if arch.startswith("efficientnet"):
        model.classifier[1] = nn.Linear(model.classifier[1].in_features,
                                        num_classes)
    elif arch.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch.startswith("vit"):
        model.heads.head = nn.Linear(model.heads.head.in_features,
                                     num_classes)
    elif arch.startswith("convnext"):
        model.classifier[2] = nn.Linear(model.classifier[2].in_features,
                                        num_classes)
    elif arch.startswith("swin"):
        model.head = nn.Linear(model.head.in_features, num_classes)
    if uses_channels_last(arch):
        model = model.to(memory_format=torch.channels_last)
    return model


def move_images(images: torch.Tensor, device: torch.device,
                channels_last: bool) -> torch.Tensor:
    if channels_last:
        return images.to(device, non_blocking=True,
                         memory_format=torch.channels_last)
    return images.to(device, non_blocking=True)


def transforms_for(size: int, center_crop: bool = False):
    # TrivialAugmentWide + RandomErasing replace the earlier fixed
    # rotation/jitter stack: both are stronger, data-driven augmentation
    # policies that consistently help dermoscopy fine-tunes, and neither
    # can invert lesion colours (which would corrupt class evidence).
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.60, 1.0),
                                     ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
        # Erase AFTER Normalize, as tools/train_extra.py already does: a
        # value=0 patch in [0, 1] space normalizes to a saturated dark
        # square (~-2.1 sigma) that teaches an occlusion artifact. The
        # default fill is the normalized mean, i.e. a neutral grey blob.
        # Measured, ConvNeXt-Tiny 10 ep seed 42, 6191-row official test:
        # this order gives MEL 0.819 / bal 0.616 / AUROC 0.926 vs
        # 0.799 / 0.611 / 0.917 for value=0 before Normalize.
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    # Same transform the serving path uses (tools/isic_common.eval_transform),
    # so validation scores and checkpoint selection cannot drift from scoring.
    return train_tf, eval_transform(size, center_crop)


class ModelEMA:
    """Exponential moving average of the weights.

    Dermoscopy fine-tunes are short and noisy (25k images, 8 classes);
    an EMA copy is a cheap, reliable accuracy stabilizer and also smooths
    the checkpoint that the calibration split later sees.
    """

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for averaged, current in zip(self.module.state_dict().values(),
                                     model.state_dict().values()):
            if averaged.dtype.is_floating_point:
                averaged.mul_(self.decay).add_(current.detach(),
                                               alpha=1.0 - self.decay)


@torch.no_grad()
def evaluate(model, loader, device,
             channels_last: bool = False
             ) -> tuple[float, float, float, float]:
    """Return (accuracy, melanoma recall, SCC recall, loss)."""
    model.eval()
    hits = total = 0
    mel_idx = CLASS_TO_IDX["Melanoma"]
    mel_hits = mel_total = 0
    scc_idx = CLASS_TO_IDX["Squamous cell carcinoma"]
    scc_hits = scc_total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for images, labels in loader:
        images = move_images(images, device, channels_last)
        labels = labels.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            logits = model(images)
        loss_sum += float(criterion(logits.float(), labels)) * labels.size(0)
        pred = logits.argmax(1)
        hits += int((pred == labels).sum())
        mel_mask = labels == mel_idx
        mel_total += int(mel_mask.sum())
        mel_hits += int((pred[mel_mask] == mel_idx).sum())
        scc_mask = labels == scc_idx
        scc_total += int(scc_mask.sum())
        scc_hits += int((pred[scc_mask] == scc_idx).sum())
        total += labels.size(0)
    return (hits / max(total, 1),
            mel_hits / max(mel_total, 1),
            scc_hits / max(scc_total, 1),
            loss_sum / max(total, 1))


def class_weights(cases: list[tuple[str, str]],
                  melanoma_weight: float = 1.0,
                  scc_weight: float = 1.0) -> torch.Tensor:
    """Inverse-sqrt frequency weights, times explicit malignancy boosts.

    The boosts change what the model optimizes; they do not replace the
    calibrated decision bias. Melanoma and SCC are both escalated as
    malignant by the referee, and SCC is the rarest class, so an extra
    weight narrows the recall gap between the two malignancies.
    """
    counts = [0] * len(CLASSES)
    for _, label in cases:
        counts[CLASS_TO_IDX[label]] += 1
    total = sum(counts)
    weights = [math.sqrt(total / (len(CLASSES) * max(c, 1))) for c in counts]
    mean = sum(weights) / len(weights)
    weights = [w / mean for w in weights]
    weights[CLASS_TO_IDX["Melanoma"]] *= melanoma_weight
    weights[CLASS_TO_IDX["Squamous cell carcinoma"]] *= scc_weight
    return torch.tensor(weights, dtype=torch.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune an ISIC2019 model.")
    parser.add_argument("--arch", choices=sorted(ARCHS), required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--melanoma-weight", type=float, default=1.0,
                        help="Extra loss weight on Melanoma (default 1.0).")
    parser.add_argument("--scc-weight", type=float, default=1.0,
                        help="Extra loss weight on SCC (default 1.0).")
    parser.add_argument("--batch-size", type=int, default=0,
                        help="Override the per-architecture batch size.")
    parser.add_argument("--select", choices=("accuracy", "sensitivity"),
                        default="sensitivity",
                        help="Checkpoint score: 0.5*acc + 0.5*melanoma recall.")
    parser.add_argument("--ema-decay", type=float, default=0.999,
                        help="Weight-EMA decay (0 disables the EMA copy).")
    parser.add_argument("--crop-eval", action="store_true",
                        help="Validate/select on an undistorted center crop "
                             "instead of squashing to a square.")
    parser.add_argument("--out", default="")
    parser.add_argument("--split-json", default="",
                        help="Optional JSON with train/calibration/val/heldout arrays.")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        print("CUDA not available; refusing to train on CPU.")
        return 1
    # Every batch has the same shape, so cuDNN can autotune once instead of
    # re-picking kernels per layer shape.
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out or (BASE_DIR / "models" / ARCH_DIRS[args.arch]))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.split_json:
        split_path = Path(args.split_json)
        if not split_path.is_absolute():
            split_path = BASE_DIR / split_path
        split_payload = json.loads(split_path.read_text())
        train_cases = [tuple(case) for case in split_payload["train"]]
        cal_cases = [
            tuple(case) for case in split_payload.get("calibration", [])
        ]
        val_cases = [tuple(case) for case in split_payload["val"]]
        heldout = [tuple(case) for case in split_payload.get("heldout", [])]
    else:
        train_cases, cal_cases, val_cases, heldout = split_for_training()
    print(f"arch={args.arch} train={len(train_cases)} "
          f"cal={len(cal_cases)} val={len(val_cases)} "
          f"heldout={len(heldout)}")

    train_tf, eval_tf = transforms_for(args.size, args.crop_eval)
    batch_size = args.batch_size or ARCHS[args.arch][1]
    loader_kwargs = dict(num_workers=args.workers, pin_memory=True,
                         persistent_workers=args.workers > 0)
    train_loader = DataLoader(SkinDataset(train_cases, train_tf),
                              batch_size=batch_size, shuffle=True,
                              **loader_kwargs)
    val_loader = DataLoader(SkinDataset(val_cases, eval_tf),
                            batch_size=64, shuffle=False, **loader_kwargs)

    device = torch.device("cuda")
    channels_last = uses_channels_last(args.arch)
    model = build_model(args.arch).to(device)
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_cases, args.melanoma_weight,
                             args.scc_weight).to(device),
        label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.05)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs,
        steps_per_epoch=steps_per_epoch, pct_start=0.15)

    best_score = -1.0
    best_acc = 0.0
    best_mel = 0.0
    best_scc = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        running = 0.0
        seen = 0
        for step, (images, labels) in enumerate(train_loader, 1):
            images = move_images(images, device, channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images)
                loss = criterion(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            running += float(loss) * labels.size(0)
            seen += labels.size(0)
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch} "
                      f"loss={running / seen:.4f}", flush=True)
        eval_model = ema.module if ema is not None else model
        val_acc, val_mel, val_scc, val_loss = evaluate(
            eval_model,
            val_loader,
            device,
            channels_last,
        )
        elapsed = time.time() - started
        score = (0.5 * val_acc + 0.5 * val_mel
                 if args.select == "sensitivity" else val_acc)
        history.append({"epoch": epoch, "train_loss": round(running / seen, 4),
                        "val_loss": round(val_loss, 4),
                        "val_accuracy": round(val_acc, 4),
                        "val_melanoma_recall": round(val_mel, 4),
                        "val_scc_recall": round(val_scc, 4),
                        "select_score": round(score, 4),
                        "seconds": round(elapsed, 1)})
        print(f"epoch {epoch}: train_loss={running / seen:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"val_mel={val_mel:.4f} val_scc={val_scc:.4f} "
              f"score={score:.4f} "
              f"({elapsed / 60:.1f} min)", flush=True)
        if score > best_score:
            best_score, best_acc, best_mel, best_scc = (
                score,
                val_acc,
                val_mel,
                val_scc,
            )
            torch.save({"model": eval_model.state_dict(), "arch": args.arch,
                        "classes": CLASSES, "size": args.size,
                        "ema": ema is not None, "ema_decay": args.ema_decay},
                       out_dir / "best.pt")
    meta = {
        "arch": args.arch,
        "classes": CLASSES,
        "size": args.size,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "train_n": len(train_cases),
        "calibration_n": len(cal_cases),
        "val_n": len(val_cases),
        "heldout_n": len(heldout),
        "melanoma_weight": args.melanoma_weight,
        "scc_weight": args.scc_weight,
        "crop_eval": args.crop_eval,
        "batch_size": batch_size,
        "select": args.select,
        "ema_decay": args.ema_decay,
        "best_val_accuracy": round(best_acc, 4),
        "best_val_melanoma_recall": round(best_mel, 4),
        "best_val_scc_recall": round(best_scc, 4),
        "best_select_score": round(best_score, 4),
        "history": history,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {out_dir / 'best.pt'} (val_acc={best_acc:.4f}, "
          f"val_mel={best_mel:.4f}, score={best_score:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
