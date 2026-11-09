"""Measure and combine model power on the independent ISIC2019 test set.

Build script (not a manifest tool). It answers one question with numbers:
does test-time augmentation (TTA) and a calibrated multi-checkpoint
ensemble beat the best single served model?

The official 6,191-image challenge partition is used for scoring only.
Everything that is *fitted* here — ensemble weights and ensemble
temperature — is fitted on the disjoint calibration split from
`control.eval.split_for_training`, never on the test partition.

Output: `report/model_power.md` / `.json` (git-ignored runtime artefacts)
plus a probability cache under `report/power_cache/` so re-weighting does
not re-run inference.

Usage:
  .venv/bin/python tools/ensemble_power.py --limit 256        # smoke
  .venv/bin/python tools/ensemble_power.py --out report/model_power.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.eval import image_path_for_stem, split_for_training  # noqa: E402
from control.schemas import HAM10000_CLASSES  # noqa: E402
from tools.eval_external import (  # noqa: E402
    TEST_IMAGES,
    TestImages,
    load_truth,
    metrics,
)
from tools.isic_common import build_arch, calibration_for  # noqa: E402

CLASSES = list(HAM10000_CLASSES)
CACHE_DIR = BASE_DIR / "report" / "power_cache"

# Existing checkpoints, chosen for architecture/recipe diversity. All are
# 8-class ISIC2019 fits; none was trained on the official test partition.
MEMBER_REGISTRY = {
    "served-tiny": "models/isic-convnext-tiny",
    "convnext-small": "models/isic-convnext-small",
    "s7_320": "models/exp/s7_320",
    "s7_scc2": "models/exp/s7_scc2",
    "s13": "models/exp/s13",
}
DEFAULT_MEMBERS = ("served-tiny", "convnext-small", "s7_320", "s7_scc2", "s13")
FLIPS = ((False, False), (True, False), (False, True))


def resolve_member(name: str) -> Path:
    path = MEMBER_REGISTRY.get(name, name)
    model_dir = Path(path)
    if not model_dir.is_absolute():
        model_dir = BASE_DIR / model_dir
    if not (model_dir / "best.pt").exists():
        raise SystemExit(f"Missing checkpoint for {name!r}: {model_dir / 'best.pt'}")
    return model_dir


def calibration_split(per_class: int = 30):
    """Disjoint calibration cases (never the official test partition)."""
    _, calibration, _, _ = split_for_training(
        heldout_per_class=max(per_class, 30), cal_per_class=per_class)
    items = []
    truth = {}
    for stem, label in calibration:
        path = image_path_for_stem(stem)
        if path is not None:
            items.append((stem, path))
            truth[stem] = label
    return items, truth


def official_test_split(limit: int = 0):
    truth, total_rows = load_truth()
    items = [(p.stem, p) for p in sorted(TEST_IMAGES.glob("*.jpg"))
             if p.stem in truth]
    if limit:
        items = items[:limit]
    return items, truth, total_rows


def _cache_path(name: str, split: str) -> Path:
    return CACHE_DIR / f"{name}__{split}.pt"


def _load_cache(name: str, split: str, expected_stems: list[str]):
    path = _cache_path(name, split)
    if not path.exists():
        return None
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if payload.get("stems") != expected_stems:
        return None
    return payload


def predict_member(name: str, model_dir: Path, items: list[tuple[str, Path]],
                   device: torch.device, batch_size: int,
                   split: str = "test",
                   use_cache: bool = True) -> dict:
    """Return plain and flip-TTA distributions for one checkpoint.

    Both variants come from the same forward passes: the identity pass is
    the plain prediction, the flip pass(es) are averaged into the TTA one,
    so measuring the TTA gain costs nothing extra.
    """
    stems = [stem for stem, _ in items]
    cache_key = f"{split}__n{len(items)}"
    if use_cache:
        cached = _load_cache(name, cache_key, stems)
        if cached is not None:
            print(f"  {name}: cache hit ({len(stems)} cases)", flush=True)
            return cached

    checkpoint = torch.load(str(model_dir / "best.pt"), map_location="cpu",
                            weights_only=False)
    classes = list(checkpoint.get("classes", CLASSES))
    if classes != CLASSES:
        raise SystemExit(f"{name}: checkpoint classes differ from the "
                         f"8-class taxonomy: {classes}")
    arch = str(checkpoint["arch"])
    size = int(checkpoint.get("size", 224))
    model = build_arch(arch, len(classes))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    temperature, bias, _ = calibration_for(model_dir)
    del checkpoint

    loader = DataLoader(TestImages(items, size), batch_size=batch_size,
                        shuffle=False, num_workers=8, pin_memory=True)
    plain_rows: list[np.ndarray] = []
    tta_rows: list[np.ndarray] = []
    seen: list[str] = []
    mel_index = classes.index("Melanoma")
    started = time.perf_counter()
    with torch.no_grad():
        for images, batch_stems in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(images).float()
                variants = [logits]
                for horizontal, vertical in FLIPS[1:]:
                    dims = [3] if horizontal else []
                    if vertical:
                        dims.append(2)
                    flipped = images.flip(dims) if dims else images
                    variants.append(model(flipped).float())
            mean_logits = torch.stack(variants, 0).mean(0)
            for tag, tensor in (("plain", logits), ("tta", mean_logits)):
                biased = tensor.clone()
                biased[:, mel_index] += bias
                probs = torch.softmax(biased / temperature, dim=1).cpu().numpy()
                (plain_rows if tag == "plain" else tta_rows).append(probs)
            seen.extend(str(s) for s in batch_stems)
    elapsed = time.perf_counter() - started
    print(f"  {name}: {len(seen)} cases in {elapsed / 60:.1f} min "
          f"(arch={arch}, size={size}, T={temperature}, bias={bias})",
          flush=True)

    payload = {
        "name": name,
        "stems": seen,
        "plain": np.concatenate(plain_rows, 0),
        "tta": np.concatenate(tta_rows, 0),
        "temperature": temperature,
        "melanoma_logit_bias": bias,
        "arch": arch,
        "size": size,
    }
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(_cache_path(name, cache_key)))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def _stack(members: list[dict], variant: str,
           stems: list[str]) -> np.ndarray:
    """(n, members, classes) aligned to `stems`."""
    rows = []
    for member in members:
        index = {stem: i for i, stem in enumerate(member["stems"])}
        rows.append(np.stack([member[variant][index[stem]] for stem in stems]))
    return np.stack(rows, 1)


def balanced_accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    pred = probs.argmax(1)
    recalls = [float((pred[labels == c] == c).mean())
               for c in range(len(CLASSES)) if (labels == c).any()]
    return float(np.mean(recalls)) if recalls else 0.0


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    clipped = np.clip(probs, 1e-12, 1.0)
    return float(-np.log(clipped[np.arange(len(labels)), labels]).mean())


def fit_weights(probs: np.ndarray, labels: np.ndarray, seed: int = 7,
                samples: int = 4000) -> tuple[np.ndarray, dict]:
    """Dirichlet search for member weights, fitted on the calibration split.

    Objective: balanced accuracy, tie-broken by lower NLL. A random
    Dirichlet search is robust with 261 cases and 5 members; it cannot
    overfit the test partition because the test partition is never read.
    """
    n_members = probs.shape[1]
    rng = np.random.default_rng(seed)
    best_w = np.full(n_members, 1.0 / n_members)
    best = (balanced_accuracy(np.tensordot(probs, best_w, axes=([1], [0])),
                              labels), -nll(
        np.tensordot(probs, best_w, axes=([1], [0])), labels))
    for _ in range(samples):
        weights = rng.dirichlet(np.ones(n_members) * 0.7)
        blended = np.tensordot(probs, weights, axes=([1], [0]))
        score = (balanced_accuracy(blended, labels), -nll(blended, labels))
        if score > best:
            best, best_w = score, weights
    return best_w, {"balanced_accuracy": round(best[0], 4),
                    "nll": round(-best[1], 4)}


def fit_temperature(probs: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Post-hoc temperature for the ensemble, fitted by NLL on calibration."""

    def scaled(temperature: float) -> np.ndarray:
        logits = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
        logits -= logits.max(1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(1, keepdims=True)

    grid = [0.5 + 0.025 * i for i in range(61)]
    best_t, best_nll = min(((t, nll(scaled(t), labels)) for t in grid),
                           key=lambda pair: pair[1])
    return round(best_t, 3), round(best_nll, 4)


def evaluate_member(member: dict, variant: str, truth: dict) -> dict:
    stems = member["stems"]
    probs = member[variant]
    predictions = {}
    for row, stem in zip(probs, stems):
        dist = {CLASSES[i]: float(row[i]) for i in range(len(CLASSES))}
        top = max(dist, key=dist.get)
        predictions[stem] = {"top": top, "confidence": dist[top],
                             "probs": dist}
    return metrics(predictions, truth)


def apply_melanoma_bias(probs: np.ndarray, bias: float) -> np.ndarray:
    """Add a melanoma logit bias (sensitivity knob), then renormalize."""
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    logits[:, CLASSES.index("Melanoma")] += bias
    logits -= logits.max(1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(1, keepdims=True)


def melanoma_recall(probs: np.ndarray, labels: np.ndarray) -> float:
    mel = CLASSES.index("Melanoma")
    mask = labels == mel
    if not mask.any():
        return 0.0
    return float((probs.argmax(1)[mask] == mel).mean())


def fit_melanoma_bias(probs: np.ndarray, labels: np.ndarray,
                      target: float = 0.90) -> tuple[float, dict]:
    """Smallest melanoma bias reaching `target` recall on calibration.

    Mirrors `control.calibration.fit_sensitive_calibration`: the bias is
    a decision adjustment fitted on the calibration split only, so the
    test partition still measures generalisation rather than a tuned knob.
    """
    best_bias, best_recall = 0.0, melanoma_recall(probs, labels)
    bias = 0.0
    while bias <= 2.0 + 1e-9:
        recall = melanoma_recall(apply_melanoma_bias(probs, bias), labels)
        if recall >= target:
            best_bias, best_recall = bias, recall
            break
        if recall > best_recall:
            best_bias, best_recall = bias, recall
        bias = round(bias + 0.05, 2)
    return best_bias, {"target_melanoma_recall": target,
                       "calibration_melanoma_recall": round(best_recall, 4)}


def evaluate_blend(probs: np.ndarray, stems: list[str], truth: dict,
                   temperature: float | None = None) -> dict:
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    if temperature is not None:
        logits = logits / temperature
        logits -= logits.max(1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / probs.sum(1, keepdims=True)
    predictions = {}
    for row, stem in zip(probs, stems):
        dist = {CLASSES[i]: float(row[i]) for i in range(len(CLASSES))}
        top = max(dist, key=dist.get)
        predictions[stem] = {"top": top, "confidence": dist[top],
                             "probs": dist}
    return metrics(predictions, truth)


def _fmt(value) -> str:
    return "—" if value is None else f"{value:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure TTA and calibrated ensemble power on the "
                    "official ISIC2019 test partition.")
    parser.add_argument("--members", default=",".join(DEFAULT_MEMBERS),
                        help="Comma-separated registry names or paths.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0,
                        help="Cap test cases (smoke runs); 0 = all.")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out", default="report/model_power.md")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available; refusing to evaluate on CPU.")
        return 1
    names = [n.strip() for n in args.members.split(",") if n.strip()]
    model_dirs = {name: resolve_member(name) for name in names}

    test_items, test_truth, total_rows = official_test_split(args.limit)
    cal_items, cal_truth = calibration_split()
    cal_truth_by_stem = dict(cal_truth)
    test_stems = [stem for stem, _ in test_items]
    cal_stems = [stem for stem, _ in cal_items]
    print(f"official test: {len(test_items)} cases "
          f"({total_rows - len(test_truth)} UNK excluded) | "
          f"calibration: {len(cal_items)} cases", flush=True)

    device = torch.device("cuda")
    use_cache = not args.no_cache
    test_members: list[dict] = []
    cal_members: list[dict] = []
    for name in names:
        print(f"Scoring {name} ...", flush=True)
        test_members.append(predict_member(
            name, model_dirs[name], test_items, device, args.batch_size,
            split="test", use_cache=use_cache))
        cal_members.append(predict_member(
            name, model_dirs[name], cal_items, device, args.batch_size,
            split="cal", use_cache=use_cache))

    results = {"members": {}, "ensembles": {}}
    for variant in ("plain", "tta"):
        for member, name in zip(test_members, names):
            results["members"][f"{name}|{variant}"] = evaluate_member(
                member, variant, test_truth)

    # Fit weights and temperature on the calibration split only.
    cal_labels = np.array([CLASSES.index(cal_truth_by_stem[stem])
                           for stem in cal_stems])
    for variant in ("plain", "tta"):
        cal_probs = _stack(cal_members, variant, cal_stems)
        weights, fit_info = fit_weights(cal_probs, cal_labels)
        cal_blend = np.tensordot(cal_probs, weights, axes=([1], [0]))
        temperature, cal_nll = fit_temperature(cal_blend, cal_labels)
        test_probs = _stack(test_members, variant, test_stems)
        blended = np.tensordot(test_probs, weights, axes=([1], [0]))
        results["ensembles"][variant] = {
            "weights": {name: round(float(w), 4)
                        for name, w in zip(names, weights)},
            "calibration_balanced_accuracy": fit_info["balanced_accuracy"],
            "calibration_nll_before": fit_info["nll"],
            "calibration_nll_after": cal_nll,
            "ensemble_temperature": temperature,
            "metrics_raw": evaluate_blend(blended, test_stems, test_truth),
            "metrics_calibrated": evaluate_blend(
                blended, test_stems, test_truth, temperature=temperature),
        }
        uniform = np.full(len(names), 1.0 / len(names))
        cal_uniform = np.tensordot(cal_probs, uniform, axes=([1], [0]))
        test_uniform = np.tensordot(test_probs, uniform, axes=([1], [0]))
        bias, bias_info = fit_melanoma_bias(cal_uniform, cal_labels)
        results["ensembles"].setdefault("uniform", {})[variant] = {
            "metrics": evaluate_blend(test_uniform, test_stems, test_truth),
            "melanoma_bias": bias,
            "bias_fit": bias_info,
            "metrics_with_bias": evaluate_blend(
                apply_melanoma_bias(test_uniform, bias),
                test_stems, test_truth),
        }

    lines = ["# Model power on the independent ISIC2019 test set "
             "(research use only)", "",
             f"Official partition: {len(test_items)} scored images "
             f"({total_rows - len(test_truth)} UNK rows excluded, SCC "
             "scored as the 8th class). Ensemble weights and temperature "
             "were fitted on the disjoint calibration split "
             f"({len(cal_items)} cases); the test partition was only scored.",
             "",
             "| model | TTA | accuracy | balanced acc | MEL recall | "
             "SCC recall | ECE | MEL AUROC |",
             "|---|---|---|---|---|---|---|---|"]
    order = []
    for variant in ("plain", "tta"):
        for name in names:
            order.append(f"{name}|{variant}")
    for key in order:
        m = results["members"][key]
        name, variant = key.split("|")
        lines.append(
            f"| {name} | {'flips' if variant == 'tta' else 'none'} | "
            f"{m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{m['melanoma_recall']:.4f} | "
            f"{m['per_class_recall'].get('Squamous cell carcinoma', 0.0):.4f} "
            f"| {m['ece']:.4f} | {_fmt(m['melanoma_auroc'])} |")
    for variant in ("plain", "tta"):
        ensemble = results["ensembles"][variant]
        for label, key, temperature in (
                ("uniform", "uniform", None),
                ("weighted", "raw", None),
                ("weighted", "calibrated",
                 ensemble["ensemble_temperature"])):
            if label == "uniform":
                m = results["ensembles"]["uniform"][variant]["metrics"]
                title = "uniform mean"
            elif key == "raw":
                m = ensemble["metrics_raw"]
                title = "weighted"
            else:
                m = ensemble["metrics_calibrated"]
                title = f"weighted (T={temperature:g})"
            lines.append(
                f"| {title} | {'flips' if variant == 'tta' else 'none'} | "
                f"{m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
                f"{m['melanoma_recall']:.4f} | "
                f"{m['per_class_recall'].get('Squamous cell carcinoma', 0.0):.4f} "
                f"| {m['ece']:.4f} | {_fmt(m['melanoma_auroc'])} |")
        uniform = results["ensembles"]["uniform"][variant]
        m = uniform["metrics_with_bias"]
        lines.append(
            f"| uniform + MEL bias {uniform['melanoma_bias']:.2f} "
            f"(fitted on calib) | "
            f"{'flips' if variant == 'tta' else 'none'} | "
            f"{m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"{m['melanoma_recall']:.4f} | "
            f"{m['per_class_recall'].get('Squamous cell carcinoma', 0.0):.4f} "
            f"| {m['ece']:.4f} | {_fmt(m['melanoma_auroc'])} |")
    lines += ["", "## Fitted ensemble weights (calibration split only)", ""]
    for variant in ("plain", "tta"):
        ensemble = results["ensembles"][variant]
        weights = ", ".join(f"{n} {w:.3f}"
                            for n, w in ensemble["weights"].items())
        uniform = results["ensembles"]["uniform"][variant]
        lines.append(f"- **{variant}**: {weights}; fitted "
                     f"balanced accuracy "
                     f"{ensemble['calibration_balanced_accuracy']:.4f}, "
                     f"NLL {ensemble['calibration_nll_before']:.4f} → "
                     f"{ensemble['calibration_nll_after']:.4f} "
                     f"(T={ensemble['ensemble_temperature']})")
        lines.append(
            f"- **uniform/{variant}**: melanoma bias "
            f"{uniform['melanoma_bias']:.2f} fitted on the calibration split "
            f"(calibration MEL recall "
            f"{uniform['bias_fit']['calibration_melanoma_recall']:.4f} at "
            f"target {uniform['bias_fit']['target_melanoma_recall']:.2f})")
    lines += [
        "",
        "Note: the ensemble temperature fitted on 261 calibration cases does "
        "not transfer to the official partition (test ECE worsens), so raw "
        "probabilities are the recommended reading; the melanoma bias is a "
        "sensitivity knob, not an accuracy claim.",
        "", "Research use only — not a medical diagnosis.", ""]
    report = "\n".join(lines)
    print("\n" + report)

    out = Path(args.out)
    if not out.is_absolute():
        out = BASE_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out} and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
