"""Score the ISIC2019 fine-tunes on the official challenge test set.

The held-out split in `control.eval` is honest but small (210 cases).
The ISIC 2019 challenge released a separate 8,238-image test partition
with its own ground truth, which was never used for training,
calibration or checkpoint selection here. This script runs any saved
ISIC2019 fine-tune over that partition in-process (batched, GPU) and
reports 8-class accuracy / balanced accuracy / melanoma recall / ECE /
melanoma AUROC, so the accuracy claim has an independent, fixed source.

All eight ISIC2019 diagnoses are scored, including SCC. UNK rows carry no
diagnosis and are excluded (their count is reported). No API, no LLM, no
agent sessions.

Usage:
  .venv/bin/python tools/eval_external.py \
      --model-dir models/isic-convnext-tiny models/isic-convnext-small \
      --out report/isic2019_test_eval.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.eval import DX_TO_CLASS  # noqa: E402
from control.schemas import HAM10000_CLASSES  # noqa: E402
from tools.isic_common import (  # noqa: E402
    build_arch,
    calibration_for,
    eval_transform,
)

CLASSES = list(HAM10000_CLASSES)
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}
TEST_DIR = BASE_DIR / "dataset" / "ISIC2019_challenge_test"
TEST_IMAGES = TEST_DIR / "ISIC_2019_Test_Input"
TEST_GROUND_TRUTH = TEST_DIR / "ISIC_2019_Test_GroundTruth.csv"
N_BINS = 15


class TestImages(Dataset):
    def __init__(self, items: list[tuple[str, Path]], size: int):
        self.items = items
        self.transform = eval_transform(size)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        stem, path = self.items[i]
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return self.transform(image), stem


def load_truth() -> tuple[dict[str, str], int]:
    """(8-class labels, total CSV rows). UNK rows carry no diagnosis."""
    labels: dict[str, str] = {}
    rows = 0
    with TEST_GROUND_TRUTH.open(encoding="utf-8") as handle:
        import csv

        for row in csv.DictReader(handle):
            rows += 1
            for code, name in DX_TO_CLASS.items():
                if row.get(code) in ("1.0", "1"):
                    labels[row["image"]] = name
    return labels, rows


def auroc(scores: list[float], gold: list[int]) -> float | None:
    """Rank-based AUROC (Mann-Whitney), no sklearn dependency."""
    positives = [s for s, g in zip(scores, gold) if g == 1]
    negatives = [s for s, g in zip(scores, gold) if g == 0]
    if not positives or not negatives:
        return None
    ranked = sorted(zip(scores, gold), key=lambda pair: pair[0])
    ranks: dict[float, float] = {}
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        ranks[ranked[i][0]] = avg_rank
        i = j + 1
    rank_sum = sum(ranks[s] for s in positives)
    n_pos, n_neg = len(positives), len(negatives)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def metrics(predictions: dict[str, dict], truth: dict[str, str]) -> dict:
    scored = {s: p for s, p in predictions.items() if s in truth}
    n = len(scored)
    if not n:
        return {"n": 0}
    hits = sum(1 for s, p in scored.items()
               if p["top"] == truth[s])
    recalls: dict[str, float] = {}
    precisions: dict[str, float] = {}
    for name in CLASSES:
        gold = [s for s in scored if truth[s] == name]
        pred = [s for s in scored if scored[s]["top"] == name]
        if gold:
            recalls[name] = round(sum(1 for s in gold
                                      if scored[s]["top"] == name) / len(gold), 4)
        if pred:
            precisions[name] = round(sum(1 for s in pred
                                         if truth[s] == name) / len(pred), 4)
    present = [c for c in CLASSES if c in recalls]
    balanced = sum(recalls[c] for c in present) / len(present) if present else 0.0

    bins = [[] for _ in range(N_BINS)]
    for s, p in scored.items():
        idx = min(int(p["confidence"] * N_BINS), N_BINS - 1)
        bins[idx].append((p["confidence"], p["top"] == truth[s]))
    ece = 0.0
    for bucket in bins:
        if bucket:
            avg_conf = sum(c for c, _ in bucket) / len(bucket)
            acc = sum(1 for _, ok in bucket if ok) / len(bucket)
            ece += len(bucket) / n * abs(avg_conf - acc)

    mel_scores = [scored[s]["probs"]["Melanoma"] for s in scored]
    mel_gold = [1 if truth[s] == "Melanoma" else 0 for s in scored]
    mel_auroc = auroc(mel_scores, mel_gold)
    return {
        "n": n,
        "accuracy": round(hits / n, 4),
        "balanced_accuracy": round(balanced, 4),
        "ece": round(ece, 4),
        "melanoma_recall": recalls.get("Melanoma", 0.0),
        "melanoma_precision": precisions.get("Melanoma", 0.0),
        "melanoma_auroc": round(mel_auroc, 4) if mel_auroc is not None else None,
        "per_class_recall": recalls,
    }


@torch.no_grad()
def predict_model(model_dir: Path, items, device, batch_size: int) -> dict:
    checkpoint = torch.load(str(model_dir / "best.pt"), map_location=device,
                            weights_only=False)
    classes = list(checkpoint.get("classes", CLASSES))
    model = build_arch(checkpoint["arch"], len(classes))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    temperature, bias, source = calibration_for(model_dir)
    mel_index = classes.index("Melanoma")
    loader = DataLoader(TestImages(items, int(checkpoint.get("size", 224))),
                        batch_size=batch_size, shuffle=False, num_workers=8,
                        pin_memory=True)
    out: dict[str, dict] = {}
    for images, stems in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(images).float()
        logits[:, mel_index] += bias
        probs = torch.softmax(logits / temperature, dim=1).cpu()
        for row, stem in zip(probs, stems):
            dist = {classes[i]: float(row[i]) for i in range(len(classes))}
            top = max(dist, key=dist.get)
            out[str(stem)] = {"top": top, "confidence": dist[top],
                              "probs": dist}
    del model
    torch.cuda.empty_cache()
    return {"predictions": out, "temperature": temperature,
            "melanoma_logit_bias": bias, "temperature_source": source,
            "arch": checkpoint["arch"], "size": checkpoint.get("size", 224)}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score ISIC2019 fine-tunes on the official test split.")
    parser.add_argument("--model-dir", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available; refusing to evaluate on CPU.")
        return 1
    if not TEST_GROUND_TRUTH.exists() or not TEST_IMAGES.exists():
        print(f"Official test split missing under {TEST_DIR}")
        return 1

    truth, total_rows = load_truth()
    paths = sorted(TEST_IMAGES.glob("*.jpg"))
    items = [(p.stem, p) for p in paths if p.stem in truth]
    if args.limit:
        items = items[:args.limit]
    excluded = total_rows - len(truth)
    print(f"test images={len(items)} total_csv_rows={total_rows} "
          f"scored_8class={len(items)} unknown_excluded={excluded}")

    device = torch.device("cuda")
    results: dict[str, dict] = {}
    for name in args.model_dir:
        model_dir = (Path(name) if Path(name).is_absolute() else BASE_DIR / name)
        if not (model_dir / "best.pt").exists():
            print(f"  {model_dir.name}: no best.pt, skipped")
            continue
        print(f"Evaluating {model_dir.name} on {len(items)} images ...",
              flush=True)
        payload = predict_model(model_dir, items, device, args.batch_size)
        payload["metrics"] = metrics(payload["predictions"], truth)
        payload["out_of_coverage_rows"] = excluded
        payload["tool"] = model_dir.name
        results[model_dir.name] = payload
        m = payload["metrics"]
        print(f"  {model_dir.name}: n={m['n']} acc={m['accuracy']:.4f} "
              f"bal={m['balanced_accuracy']:.4f} MEL={m['melanoma_recall']:.4f} "
              f"AUROC={m['melanoma_auroc']} ECE={m['ece']:.4f}")

    if not results:
        print("No models evaluated.")
        return 1

    lines = ["# Independent ISIC2019 test evaluation (research use only)", "",
             f"Generated: {datetime.now(timezone.utc).isoformat()}",
             f"Partition: official challenge test ({len(items)} images; "
             f"{excluded} UNK rows excluded, SCC scored as the 8th class).",
             "",
             "| model | n | accuracy | balanced acc | MEL recall | MEL AUROC | ECE |",
             "|---|---|---|---|---|---|---|"]
    for name, payload in results.items():
        m = payload["metrics"]
        lines.append(
            f"| {name} | {m['n']} | {m['accuracy']:.4f} | "
            f"{m['balanced_accuracy']:.4f} | {m['melanoma_recall']:.4f} | "
            f"{m['melanoma_auroc']} | {m['ece']:.4f} |")
    lines += ["", "Per-class recall:", ""]
    for name, payload in results.items():
        detail = ", ".join(f"{c.split()[0].lower()} {v:.2f}"
                           for c, v in payload["metrics"]["per_class_recall"].items())
        lines.append(f"- **{name}**: {detail}")
    lines += ["", "Research use only — not a medical diagnosis.", ""]
    report = "\n".join(lines)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else BASE_DIR / "report" / f"isic2019_test_eval_{stamp}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    json_out = out.with_suffix(".json")
    json_out.write_text(json.dumps(
        {name: {k: v for k, v in payload.items() if k != "predictions"}
         for name, payload in results.items()}, indent=2), encoding="utf-8")
    print(report)
    print(f"Wrote {out} and {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
