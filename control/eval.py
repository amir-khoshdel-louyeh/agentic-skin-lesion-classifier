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


@lru_cache(maxsize=4)
def lesion_index(root_str: str) -> dict[str, str]:
    """Map image stems to lesion IDs. A missing ID becomes image-specific."""
    root = Path(root_str)
    path = root / "dataset" / "ISIC2019_full" / "ISIC_2019_Training_Metadata.csv"
    out: dict[str, str] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            stem = str(row.get("image") or "").strip()
            lesion = str(row.get("lesion_id") or "").strip()
            if stem:
                out[stem] = lesion if lesion else f"__image__:{stem}"
    return out


def lesion_id_for_stem(stem: str, root: Path = ROOT_DIR) -> str:
    """Return the lesion group for a stem, with a stem-specific fallback."""
    index = lesion_index(str(root.resolve()))
    return index.get(stem, f"__image__:{stem}")


def lesion_ids_for_cases(
    cases: list[tuple[str, str]],
    root: Path = ROOT_DIR,
) -> set[str]:
    return {lesion_id_for_stem(stem, root) for stem, _ in cases}


def _group_cases(
    cases: list[tuple[str, str]],
    rng: random.Random,
    root: Path = ROOT_DIR,
) -> list[list[tuple[str, str]]]:
    """Group all diagnoses/images belonging to the same lesion."""
    by_lesion: dict[str, list[tuple[str, str]]] = {}
    for stem, label in cases:
        lesion = lesion_id_for_stem(stem, root)
        by_lesion.setdefault(lesion, []).append((stem, label))
    groups = list(by_lesion.values())
    rng.shuffle(groups)
    return groups


def _take_groups_by_class(
    cases: list[tuple[str, str]],
    target_by_label: dict[str, int],
    rng: random.Random,
    root: Path = ROOT_DIR,
) -> dict[str, list[tuple[str, str]]]:
    """Take enough lesion groups for each label and keep all whole lesions."""
    remaining = list(cases)
    allocated: dict[str, list[tuple[str, str]]] = {}
    for label in SPLIT_ORDER:
        target = target_by_label.get(label, 0)
        if target <= 0:
            allocated[label] = []
            continue
        groups = _group_cases(remaining, rng, root)
        selected: list[tuple[str, str]] = []
        selected_lesions: set[str] = set()
        count = 0
        for group in groups:
            if count >= target:
                break
            if not any(case_label == label for _, case_label in group):
                continue
            selected.extend(group)
            selected_lesions.update(
                lesion_id_for_stem(stem, root) for stem, _ in group
            )
            count += sum(case_label == label for _, case_label in group)
        allocated[label] = selected
        remaining = [
            case for case in remaining
            if lesion_id_for_stem(case[0], root) not in selected_lesions
        ]
    return allocated


def heldout_split(
    seed: int = HELDOUT_SEED,
    per_class: int = HELDOUT_PER_CLASS,
    root: Path = ROOT_DIR,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Stratified lesion-group split: (fit_pool, heldout)."""
    gt = load_ground_truth(root)
    demo_stems = prompt_stems(root)
    eligible: list[tuple[str, str]] = []
    for stem, label in gt.items():
        if stem in demo_stems:
            continue
        if image_path_for_stem(stem, root) is None:
            continue
        eligible.append((stem, label))
    rng = random.Random(seed)
    remaining = list(eligible)
    heldout_stems: set[str] = set()
    heldout_lesions: set[str] = set()
    for label in SPLIT_ORDER:
        groups = _group_cases(remaining, rng, root)
        count = 0
        for group in groups:
            if count >= per_class:
                break
            if not any(case_label == label for _, case_label in group):
                continue
            lesions = {
                lesion_id_for_stem(stem, root) for stem, _ in group
            }
            if lesions & heldout_lesions:
                continue
            for stem, case_label in group:
                heldout_stems.add(stem)
                heldout_lesions.update(lesions)
                if case_label == label:
                    count += 1
        remaining = [
            case for case in remaining
            if lesion_id_for_stem(case[0], root) not in heldout_lesions
        ]
    heldout = [case for case in eligible if case[0] in heldout_stems]
    fit = [case for case in eligible if case[0] not in heldout_stems]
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
    """Deterministic lesion-group (train, cal, val, heldout) split."""
    fit, heldout = heldout_split(seed=seed, per_class=heldout_per_class,
                                 root=root)
    rng = random.Random(CALIBRATION_SEED)
    val_allocated = _take_groups_by_class(
        fit,
        {label: val_per_class for label in SPLIT_ORDER},
        rng,
        root,
    )
    val = [case for label in SPLIT_ORDER for case in val_allocated[label]]
    val_lesions = lesion_ids_for_cases(val, root)
    remaining = [
        case for case in fit
        if lesion_id_for_stem(case[0], root) not in val_lesions
    ]
    calibration_allocated = _take_groups_by_class(
        remaining,
        {label: cal_per_class for label in SPLIT_ORDER},
        rng,
        root,
    )
    calibration = [
        case for label in SPLIT_ORDER
        for case in calibration_allocated[label]
    ]
    calibration_lesions = lesion_ids_for_cases(calibration, root)
    train = [
        case for case in remaining
        if lesion_id_for_stem(case[0], root) not in calibration_lesions
    ]
    rng.shuffle(train)
    rng.shuffle(calibration)
    rng.shuffle(val)
    return train, calibration, val, heldout


def grouped_cv_splits(
    n_splits: int = 5,
    seed: int = HELDOUT_SEED,
    heldout_per_class: int = 30,
    root: Path = ROOT_DIR,
) -> list[tuple[list[tuple[str, str]], list[tuple[str, str]]]]:
    """Generate grouped CV splits over the final fit pool."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    fit, _ = heldout_split(
        seed=seed,
        per_class=heldout_per_class,
        root=root,
    )
    try:
        from sklearn.model_selection import StratifiedGroupKFold
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required for grouped CV") from exc

    stems = [stem for stem, _ in fit]
    labels = [label for _, label in fit]
    groups = [lesion_id_for_stem(stem, root) for stem in stems]
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    out: list[
        tuple[list[tuple[str, str]], list[tuple[str, str]]]
    ] = []
    for train_positions, val_positions in splitter.split(stems, labels, groups):
        train = [(stems[i], labels[i]) for i in train_positions]
        val = [(stems[i], labels[i]) for i in val_positions]
        out.append((train, val))
    return out
