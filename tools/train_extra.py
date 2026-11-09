"""Build the 8-class fast-tier CNN and the 8-class multimodal fusion model.

The vendored tier weights (`models/derm-cnn`, `models/dermai-b0`,
`models/multimodal`) only know seven HAM10000 classes and cannot predict
SCC. This script retrains the two architectures that have no ISIC2019
fine-tune on all eight diagnoses, using the same disjoint
train/calibration/validation/held-out split as `tools/train_isic.py`.

Targets:
  fast        models/derm-cnn-8class/best.pt     (160px MobileNetV3-Large)
  multimodal  models/multimodal-8class/best.pt   (224px image+metadata)

The EfficientNet-B0 mid tier is built by `tools/train_isic.py --arch
efficientnet_b0`, which shares the same split and checkpoint format.

Usage:
  .venv/bin/python tools/train_extra.py --target fast --epochs 15
  .venv/bin/python tools/train_extra.py --target multimodal --epochs 12
  .venv/bin/python tools/train_extra.py --target both
"""

from __future__ import annotations

import argparse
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
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.eval import image_path_for_stem, split_for_training  # noqa: E402
from control.schemas import HAM10000_CLASSES  # noqa: E402
from tools.fast_cnn_common import FastCNN  # noqa: E402
from tools.multimodal_common import load_arch, load_metadata  # noqa: E402
from tools.train_isic import ModelEMA, class_weights  # noqa: E402

CLASSES = list(HAM10000_CLASSES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
MEL_IDX = CLASS_TO_IDX["Melanoma"]
SCC_IDX = CLASS_TO_IDX["Squamous cell carcinoma"]

FAST_DIR = BASE_DIR / "models" / "derm-cnn-8class"
MM_DIR = BASE_DIR / "models" / "multimodal-8class"

NORMALIZE = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def fast_transforms(size: int):
    # Mild, photometric-only augmentation: a 128px pretrained backbone does
    # not need TrivialAugmentWide, and erasing now runs AFTER Normalize so a
    # masked patch is mean-grey rather than a clipped black square.
    return (
        transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.65, 1.0),
                                         ratio=(0.80, 1.25)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(0.15, 0.15, 0.10, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(*NORMALIZE),
            transforms.RandomErasing(p=0.10, scale=(0.02, 0.08)),
        ]),
        transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(*NORMALIZE),
        ]),
    )


def fusion_transforms(size: int):
    return (
        transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.65, 1.0),
                                         ratio=(0.80, 1.25)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.TrivialAugmentWide(),
            transforms.ToTensor(),
            transforms.Normalize(*NORMALIZE),
            transforms.RandomErasing(p=0.10, scale=(0.02, 0.08)),
        ]),
        transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(*NORMALIZE),
        ]),
    )


class ImageDataset(Dataset):
    def __init__(self, cases: list[tuple[str, str]], transform):
        self.cases = cases
        self.transform = transform

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, i: int):
        stem, label = self.cases[i]
        image = ImageOps.exif_transpose(Image.open(image_path_for_stem(stem)))
        return (self.transform(image.convert("RGB")),
                CLASS_TO_IDX[label])


class FusionDataset(Dataset):
    """Image + precomputed metadata vector.

    The metadata vector is built once per stem, not per worker: the
    encoder lives on the vendored `arch` module, and Python 3.14's
    forkserver DataLoader workers require every dataset attribute to be
    picklable (modules are not). Precomputing also avoids re-encoding
    the same record on every epoch.
    """

    def __init__(self, cases: list[tuple[str, str]], transform,
                 meta_vectors: dict[str, torch.Tensor]):
        self.cases = cases
        self.transform = transform
        self.meta_vectors = meta_vectors

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, i: int):
        stem, label = self.cases[i]
        image = ImageOps.exif_transpose(Image.open(image_path_for_stem(stem)))
        return (self.transform(image.convert("RGB")),
                self.meta_vectors[stem], CLASS_TO_IDX[label])


@torch.no_grad()
def evaluate(model, loader, device, has_meta: bool):
    """Return (accuracy, melanoma recall, SCC recall, loss)."""
    model.eval()
    hits = total = 0
    mel_hits = mel_total = scc_hits = scc_total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for batch in loader:
        if has_meta:
            images, meta, labels = batch
            meta = meta.to(device)
        else:
            images, labels = batch
            meta = None
        images, labels = images.to(device), labels.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            logits = model(images, meta) if has_meta else model(images)
        loss_sum += float(criterion(logits.float(), labels)) * labels.size(0)
        pred = logits.argmax(1)
        hits += int((pred == labels).sum())
        mel_mask = labels == MEL_IDX
        mel_total += int(mel_mask.sum())
        mel_hits += int((pred[mel_mask] == MEL_IDX).sum())
        scc_mask = labels == SCC_IDX
        scc_total += int(scc_mask.sum())
        scc_hits += int((pred[scc_mask] == SCC_IDX).sum())
        total += labels.size(0)
    return (hits / max(total, 1),
            mel_hits / max(mel_total, 1),
            scc_hits / max(scc_total, 1),
            loss_sum / max(total, 1))


def run(target: str, args) -> int:
    train_cases, _cal_cases, val_cases, heldout = split_for_training(
        heldout_per_class=30)
    size = args.size or (160 if target == "fast" else 224)
    epochs = args.epochs or (15 if target == "fast" else 12)
    batch_size = args.batch_size or (128 if target == "fast" else 32)
    lr = args.lr or (2.5e-4 if target == "fast" else 3e-4)
    out_dir = FAST_DIR if target == "fast" else MM_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"target={target} train={len(train_cases)} val={len(val_cases)} "
          f"heldout={len(heldout)} size={size} epochs={epochs} "
          f"batch={batch_size}", flush=True)

    device = torch.device("cuda")
    loader_kwargs = dict(num_workers=args.workers, pin_memory=True,
                         persistent_workers=args.workers > 0)
    if target == "fast":
        train_tf, eval_tf = fast_transforms(size)
        model = FastCNN(len(CLASSES), pretrained=True).to(device)
        train_loader = DataLoader(ImageDataset(train_cases, train_tf),
                                  batch_size=batch_size, shuffle=True,
                                  **loader_kwargs)
        val_loader = DataLoader(ImageDataset(val_cases, eval_tf),
                                batch_size=256, shuffle=False,
                                **loader_kwargs)
        has_meta = False
    else:
        arch = load_arch()
        meta = load_metadata()
        train_tf, eval_tf = fusion_transforms(size)
        model = arch.CrossAttentionFusionModel(meta_dim=19,
                                               num_classes=len(CLASSES))
        model.to(device)
        def metadata_vectors(cases):
            return {
                stem: arch.encode_metadata(
                    age=meta.get(stem, {}).get("age"),
                    sex=meta.get(stem, {}).get("sex"),
                    localization=meta.get(stem, {}).get("localization"))
                for stem, _ in cases
            }

        train_meta = metadata_vectors(train_cases)
        val_meta = metadata_vectors(val_cases)
        train_loader = DataLoader(
            FusionDataset(train_cases, train_tf, train_meta),
            batch_size=batch_size, shuffle=True, **loader_kwargs)
        val_loader = DataLoader(
            FusionDataset(val_cases, eval_tf, val_meta),
            batch_size=128, shuffle=False, **loader_kwargs)
        has_meta = True

    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_cases, args.melanoma_weight,
                             args.scc_weight).to(device),
        label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs,
        steps_per_epoch=len(train_loader), pct_start=0.15)

    best_score = -1.0
    best = {}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.time()
        running = seen = 0
        for step, batch in enumerate(train_loader, 1):
            if has_meta:
                images, meta, labels = batch
                images, meta = images.to(device), meta.to(device)
            else:
                images, labels = batch
                images = images.to(device)
                meta = None
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images, meta) if has_meta else model(images)
                loss = criterion(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            running += float(loss.detach()) * labels.size(0)
            seen += labels.size(0)
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running / seen:.4f}", flush=True)
        eval_model = ema.module if ema is not None else model
        acc, mel, scc, val_loss = evaluate(eval_model, val_loader, device,
                                           has_meta)
        score = 0.5 * acc + 0.5 * mel
        history.append({"epoch": epoch,
                        "train_loss": round(running / seen, 4),
                        "val_loss": round(val_loss, 4),
                        "val_accuracy": round(acc, 4),
                        "val_melanoma_recall": round(mel, 4),
                        "val_scc_recall": round(scc, 4),
                        "select_score": round(score, 4),
                        "seconds": round(time.time() - started, 1)})
        print(f"epoch {epoch}: train_loss={running / seen:.4f} "
              f"val_loss={val_loss:.4f} acc={acc:.4f} MEL={mel:.4f} "
              f"SCC={scc:.4f} score={score:.4f} "
              f"({time.time() - started:.0f}s)", flush=True)
        if score > best_score:
            best_score = score
            best = {"val_accuracy": acc, "val_melanoma_recall": mel,
                    "val_scc_recall": scc}
            torch.save({"model": eval_model.state_dict(),
                        "arch": ("fast_cnn" if target == "fast"
                                 else "cross_attention_fusion"),
                        "classes": CLASSES, "size": size, "meta_dim": 19,
                        "ema_decay": args.ema_decay}, out_dir / "best.pt")

    meta_payload = {
        "arch": "fast_cnn" if target == "fast" else "cross_attention_fusion",
        "classes": CLASSES,
        "size": size,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "seed": args.seed,
        "train_n": len(train_cases),
        "val_n": len(val_cases),
        "heldout_n": len(heldout),
        "melanoma_weight": args.melanoma_weight,
        "scc_weight": args.scc_weight,
        "ema_decay": args.ema_decay,
        "best": {k: round(v, 4) for k, v in best.items()},
        "best_select_score": round(best_score, 4),
        "history": history,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta_payload, indent=2))
    print(f"Wrote {out_dir / 'best.pt'} {meta_payload['best']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("fast", "multimodal", "both"),
                        default="both")
    parser.add_argument("--epochs", type=int, default=0,
                        help="0 uses the per-target default.")
    parser.add_argument("--size", type=int, default=0,
                        help="0 uses the per-target default.")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--melanoma-weight", type=float, default=2.0)
    parser.add_argument("--scc-weight", type=float, default=1.5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    args = parser.parse_args()

    # Python 3.14 defaults to forkserver, which pickles every dataset and
    # exhausts the forkserver's file descriptors on this loader; fork is
    # safe here (single-threaded setup, Linux) and matches the older
    # default these training scripts were written against.
    import multiprocessing as mp

    try:
        mp.set_start_method("fork", force=True)
    except (RuntimeError, ValueError):
        pass

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        print("CUDA not available; refusing to train on CPU.")
        return 1

    targets = (("fast", "multimodal") if args.target == "both"
               else (args.target,))
    for target in targets:
        code = run(target, args)
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
