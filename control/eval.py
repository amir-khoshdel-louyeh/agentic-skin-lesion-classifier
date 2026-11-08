"""Ground-truth scoring harness (Phase 2, split discipline Phase 10).

Maps local ISIC2019 images to labels via the HAM10000 training CSV,
using the same 8 class names as control.schemas (SCC included). `heldout_split()` is
the ONLY honest evaluation split: stratified, seeded, disjoint from the
fit pool, and excluding the 24 prompt demo images (which live inside the
training table, so measuring on them is optimistic).
"""

import csv
import random
from functools import lru_cache
from pathlib import Path

import yaml

from control.paths import ROOT_DIR
from control.schemas import HAM10000_CLASSES

# Splits are built in this order. The seven legacy classes stay in their
# original alphabetical order so their seeded membership is byte-identical;
# SCC is appended so adding it cannot reshuffle an earlier class.
SPLIT_ORDER = tuple(
    c for c in sorted(HAM10000_CLASSES) if c != "Squamous cell carcinoma"
) + ("Squamous cell carcinoma",)

HELDOUT_SEED = 42
HELDOUT_PER_CLASS = 25

# Training/calibration split seeds (disjoint from the held-out seed).
CALIBRATION_SEED = 11
TRAIN_VAL_PER_CLASS = 15
TRAIN_CAL_PER_CLASS = 30

# Demo images (prompt.yaml) — excluded from every fit pool: they are the
# showcase set, and they sit inside the training table (leakage if scored).
# `prompt_stems()` unions this list with the stems actually present in
# prompt.yaml, because the constant went stale: prompt.yaml grew to 24
# records while the literal kept 16, so 8 showcase images leaked back into
# the "honest" split (ISIC_0025504 landed in held-out).
PROMPT_STEMS = {
    "ISIC_0000000", "ISIC_0000001", "ISIC_0000002", "ISIC_0000003",
    "ISIC_0000013", "ISIC_0000074", "ISIC_0024345", "ISIC_0025302",
    "ISIC_0025509", "ISIC_0025513", "ISIC_0025758", "ISIC_0025767",
    "ISIC_0025781", "ISIC_0056166", "ISIC_0056176", "ISIC_0056302",
}

def prompt_stems(root: Path = ROOT_DIR) -> set[str]:
    """Demo-image stems: the vendored list plus every stem in prompt.yaml.

    Deriving from prompt.yaml keeps the
    "demo images never enter fit or held-out" invariant from going stale
    as cases are added. Unreadable/invalid prompt.yaml degrades to the
    vendored literals (never a crash, never a silent empty set).
    """
    stems = set(PROMPT_STEMS)
    try:
        records = yaml.safe_load(
            (root / "prompt.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return stems
    for record in records or []:
        if not isinstance(record, dict):
            continue
        image = record.get("image_path")
        if isinstance(image, str) and image.strip():
            stems.add(Path(image).stem)
    return stems


DX_TO_CLASS = {
    "MEL": "Melanoma",
    "NV": "Melanocytic nevi",
    "BCC": "Basal cell carcinoma",
    "AK": "Actinic keratoses",
    "BKL": "Benign keratosis",
    "DF": "Dermatofibroma",
    "VASC": "Vascular lesions",
    "SCC": "Squamous cell carcinoma",
}


def load_ground_truth(root: Path = ROOT_DIR) -> dict[str, str]:
    csv_path = root / "dataset" / "ISIC2019_full" / "ISIC_2019_Training_GroundTruth.csv"
    labels: dict[str, str] = {}
    with csv_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for code, name in DX_TO_CLASS.items():
                if row.get(code) == "1.0" or row.get(code) == "1":
                    labels[row["image"]] = name
    return labels


def score(
    predictions: dict[str, tuple[str, float]],
    ground_truth: dict[str, str],
) -> dict[str, object]:
    """predictions: image_stem -> (predicted_class, confidence)."""
    hits = 0
    total = 0
    conf_sum = 0.0
    per_class: dict[str, dict[str, int]] = {}
    for stem, truth in ground_truth.items():
        if stem not in predictions:
            continue
        pred, conf = predictions[stem]
        total += 1
        conf_sum += conf
        slot = per_class.setdefault(truth, {"n": 0, "hits": 0})
        slot["n"] += 1
        if pred == truth:
            hits += 1
            slot["hits"] += 1
    return {
        "n": total,
        "accuracy": round(hits / total, 4) if total else 0.0,
        "avg_confidence": round(conf_sum / total, 4) if total else 0.0,
        "per_class": {
            name: {
                "n": s["n"],
                "accuracy": round(s["hits"] / s["n"], 4) if s["n"] else 0.0,
            }
            for name, s in sorted(per_class.items())
        },
    }


def local_image_stems(root: Path = ROOT_DIR) -> list[str]:
    test = list((root / "dataset" / "ISIC2019_test").glob("*.jpg"))
    full = list((root / "dataset" / "ISIC2019_full").glob("*/*.jpg"))
    return sorted({p.stem for p in test + full})


@lru_cache(maxsize=4)
def image_index(root_str: str) -> dict[str, Path]:
    """stem -> image file, built once per root (test dir wins over full).

    The previous per-stem `glob` scanned 25k files on every miss; the
    held-out split and the training loop resolve thousands of stems, so
    a single directory scan keeps split building and evaluation fast.
    """
    root = Path(root_str)
    index = {p.stem: p for p in
             (root / "dataset" / "ISIC2019_test").glob("*.jpg")}
    for path in (root / "dataset" / "ISIC2019_full").glob("*/*.jpg"):
        index.setdefault(path.stem, path)
    return index


def image_path_for_stem(stem: str, root: Path = ROOT_DIR) -> Path | None:
    """Resolve a stem to its file: test dir first, then full class folders."""
    return image_index(str(root.resolve())).get(stem)


def heldout_split(
    seed: int = HELDOUT_SEED,
    per_class: int = HELDOUT_PER_CLASS,
    root: Path = ROOT_DIR,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Stratified (stem, label) split: (fit_pool, heldout).

    Deterministic in `seed`. Held-out takes `per_class` stems per class;
    prompt demo stems never enter the fit pool. UNK rows have no diagnosis
    and are excluded from both. Classes are visited in schema order, with
    SCC last, so adding it leaves every earlier class's split unchanged.
    """
    gt = load_ground_truth(root)
    demo_stems = prompt_stems(root)
    by_class: dict[str, list[str]] = {}
    for stem, label in gt.items():
        if stem in demo_stems:
            continue
        if image_path_for_stem(stem, root) is None:
            continue
        by_class.setdefault(label, []).append(stem)
    rng = random.Random(seed)
    heldout: list[tuple[str, str]] = []
    fit: list[tuple[str, str]] = []
    for label in SPLIT_ORDER:
        stems = sorted(by_class.get(label, []))
        if not stems:
            continue
        rng.shuffle(stems)
        take = min(per_class, len(stems))
        heldout += [(s, label) for s in stems[:take]]
        fit += [(s, label) for s in stems[take:]]
    rng.shuffle(heldout)
    rng.shuffle(fit)
    return fit, heldout


def split_for_training(
    heldout_per_class: int = 30,
    val_per_class: int = TRAIN_VAL_PER_CLASS,
    cal_per_class: int = TRAIN_CAL_PER_CLASS,
    seed: int = HELDOUT_SEED,
    root: Path = ROOT_DIR,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]],
           list[tuple[str, str]], list[tuple[str, str]]]:
    """Deterministic (train, calibration, val, heldout) for local fits.

    Held-out stays untouched by training and by temperature fitting: the
    fit pool is carved into train / calibration (temperature) / val
    (checkpoint selection), all stratified and disjoint. Demo stems stay
    excluded through `heldout_split`.
    """
    fit, heldout = heldout_split(seed=seed, per_class=heldout_per_class,
                                 root=root)
    by_class: dict[str, list[str]] = {}
    for stem, label in fit:
        by_class.setdefault(label, []).append(stem)
    rng = random.Random(CALIBRATION_SEED)
    train: list[tuple[str, str]] = []
    calibration: list[tuple[str, str]] = []
    val: list[tuple[str, str]] = []
    for label in SPLIT_ORDER:
        stems = sorted(by_class.get(label, []))
        if not stems:
            continue
        rng.shuffle(stems)
        val += [(s, label) for s in stems[:val_per_class]]
        calibration += [(s, label)
                        for s in stems[val_per_class:val_per_class + cal_per_class]]
        train += [(s, label)
                  for s in stems[val_per_class + cal_per_class:]]
    rng.shuffle(train)
    rng.shuffle(calibration)
    rng.shuffle(val)
    return train, calibration, val, heldout
