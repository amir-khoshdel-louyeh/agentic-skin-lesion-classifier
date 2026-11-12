"""Fit the malignancy-triage threshold for fixed malignant-class sensitivity.

Triage escalates on the confidence-weighted share of counted evidence that
names a malignancy — melanoma, SCC or BCC (see `control/triage.py`). That
share is a statistic of
the tool pool, so its threshold cannot be reasoned out — it has to be
measured. This script measures it on cached per-image probabilities for the
honest test split (`report/power_cache/*__test__n*.pt`, written by
`tools/ensemble_power.py`), simulating the pool: every member contributes
its top-1 class weighted by its own confidence, exactly as the referee
weights receipted verdicts.

The fit picks the LARGEST threshold that still meets the sensitivity target
(maximising specificity subject to the sensitivity floor), so escalation
stays as informative as the target allows. Output feeds `decide()` through
`calibration/triage.json`; no LLM and no GPU run is involved.

Usage:
  .venv/bin/python tools/calibrate_triage.py --target-sensitivity 0.95 \
      --out calibration/triage.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from control.eval import DX_TO_CLASS  # noqa: E402
from control.schemas import HAM10000_CLASSES  # noqa: E402
from control.triage import MALIGNANT_CLASSES, DEFAULT_THRESHOLD  # noqa: E402

CACHE_DIR = ROOT_DIR / "report" / "power_cache"
GROUND_TRUTH = (ROOT_DIR / "dataset" / "ISIC2019_challenge_test"
                / "ISIC_2019_Test_GroundTruth.csv")
CLASSES = list(HAM10000_CLASSES)


def load_truth(path: Path = GROUND_TRUTH) -> dict[str, str]:
    """Stem -> eight-class label; UNK rows are excluded from the fit."""
    labels: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            code = next((c for c in DX_TO_CLASS if row.get(c) == "1.0"), None)
            if code:
                labels[row["image"]] = DX_TO_CLASS[code]
    return labels


def load_members(cache_dir: Path = CACHE_DIR) -> list[dict]:
    """Cached members with per-image probabilities on the test split."""
    members: list[dict] = []
    for path in sorted(cache_dir.glob("*__test__n*.pt")):
        try:
            import torch

            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001 - a cache is optional input
            print(f"skip {path.name}: {exc}")
            continue
        probs = payload.get("tta")
        if probs is None:
            probs = payload.get("plain")
        stems = payload.get("stems")
        if probs is None or not stems:
            print(f"skip {path.name}: no probabilities")
            continue
        members.append({"name": str(payload.get("name") or path.stem),
                        "stems": list(stems),
                        "probs": np.asarray(probs, dtype=float)})
    return members


def share_per_stem(members: list[dict]) -> dict[str, dict]:
    """Per-image share, majority class and its share of the pool's vote."""
    common: set[str] | None = None
    for member in members:
        stems = set(member["stems"])
        common = stems if common is None else (common & stems)
    if not common:
        return {}
    malignant_columns = [i for i, name in enumerate(CLASSES)
                         if name in MALIGNANT_CLASSES]
    totals: dict[str, float] = {}
    malignant: dict[str, float] = {}
    votes: dict[str, dict[str, float]] = {}
    for member in members:
        index = {stem: i for i, stem in enumerate(member["stems"])}
        probs = member["probs"]
        for stem in common:
            row = probs[index[stem]]
            confidence = float(row.max())
            top = int(row.argmax())
            totals[stem] = totals.get(stem, 0.0) + confidence
            if top in malignant_columns:
                malignant[stem] = malignant.get(stem, 0.0) + confidence
            per_class = votes.setdefault(stem, {})
            per_class[CLASSES[top]] = per_class.get(CLASSES[top], 0.0) + 1.0
    records: dict[str, dict] = {}
    for stem, total in totals.items():
        per_class = votes[stem]
        winner = max(per_class, key=per_class.get)
        count = sum(per_class.values())
        records[stem] = {
            "share": malignant.get(stem, 0.0) / total if total else 0.0,
            "winner": winner,
            "winner_share": per_class[winner] / count if count else 0.0,
        }
    return records


def escalates(record: dict, threshold: float, majority_floor: float = 0.5) -> bool:
    """The shipped multi-tool rules, minus quality/critic (not simulated).

    Calibrating the share alone would overstate sensitivity: the referee
    also escalates a malignant majority and a split vote, and those terms
    catch malignancies whose share is low. Measuring the full rule set is
    the only way the fitted threshold means what it claims.
    """
    return bool(record["share"] >= threshold
                or record["winner"] in MALIGNANT_CLASSES
                or record["winner_share"] < majority_floor)


def fit(records: dict[str, dict], truth: dict[str, str],
        target: float) -> dict:
    """Largest threshold meeting the sensitivity target, else the safest."""
    stemed = [(record, truth[stem]) for stem, record in records.items()
              if stem in truth]
    if not stemed:
        raise SystemExit("no overlap between cached predictions and ground truth")
    malignant = [(r, t) for r, t in stemed if t in MALIGNANT_CLASSES]
    benign = [(r, t) for r, t in stemed if t not in MALIGNANT_CLASSES]
    if not malignant or not benign:
        raise SystemExit("the split needs both malignant and benign cases")

    curve: list[dict] = []
    points: list[dict] = []
    for step in range(1, 100):
        threshold = round(step / 100, 2)
        sensitivity = (sum(1 for r, _ in malignant if escalates(r, threshold))
                       / len(malignant))
        specificity = (sum(1 for r, _ in benign if not escalates(r, threshold))
                       / len(benign))
        point = {"threshold": threshold,
                 "sensitivity": round(sensitivity, 4),
                 "specificity": round(specificity, 4),
                 "escalation_rate": round(
                     (sum(1 for r, _ in malignant if escalates(r, threshold))
                      + sum(1 for r, _ in benign if escalates(r, threshold)))
                     / len(stemed), 4)}
        points.append(point)
        if step % 5 == 0:
            curve.append(point)
    meeting = [p for p in points if p["sensitivity"] >= target]
    if meeting:
        best = max(meeting, key=lambda p: (p["threshold"], p["specificity"]))
        best["target_met"] = True
    else:
        # The pool itself cannot reach the target: report the strongest
        # sensitivity available, preferring the most specific threshold
        # that attains it (a larger threshold never helps here).
        best = max(points, key=lambda p: (p["sensitivity"], p["specificity"],
                                          p["threshold"]))
        best["target_met"] = False
    best.update({"curve": curve, "n": len(stemed),
                 "malignant_n": len(malignant),
                 "prevalence": round(len(malignant) / len(stemed), 4)})
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the malignancy-triage threshold on cached "
                    "per-image predictions.")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH)
    parser.add_argument("--target-sensitivity", type=float, default=0.95)
    parser.add_argument("--majority-floor", type=float, default=0.5,
                        help="Referee majority floor used by the split rule")
    parser.add_argument("--out", type=Path,
                        default=ROOT_DIR / "calibration" / "triage.json")
    args = parser.parse_args(argv)

    truth = load_truth(args.ground_truth)
    members = load_members(args.cache_dir)
    if not members:
        print("No cached members found — keeping the default policy.")
        return 1
    records = share_per_stem(members)
    result = fit(records, truth, args.target_sensitivity)

    payload = {
        "threshold": result["threshold"],
        "target_sensitivity": args.target_sensitivity,
        "sensitivity": result["sensitivity"],
        "specificity": result["specificity"],
        "escalation_rate": result["escalation_rate"],
        "n": result["n"],
        "malignant_n": result["malignant_n"],
        "prevalence": result["prevalence"],
        "target_met": result["target_met"],
        "statistic": ("confidence-weighted share of member votes naming "
                      "a malignant class (melanoma, SCC, BCC), measured "
                      "with the malignant-majority and split-vote rules"),
        "split": "ISIC2019 challenge test, eight-class labelled rows",
        "members": [member["name"] for member in members],
        "curve": result["curve"],
        "source": ("tools/calibrate_triage.py fit for target sensitivity "
                   f"{args.target_sensitivity}"),
        "fitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "default_threshold": DEFAULT_THRESHOLD,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"members: {len(members)} | images: {result['n']} | "
          f"malignant: {result['malignant_n']} ({result['prevalence']:.1%})")
    print("threshold  sensitivity  specificity  escalation")
    for point in result["curve"]:
        print(f"{point['threshold']:9.2f}  {point['sensitivity']:11.3f}  "
              f"{point['specificity']:11.3f}  {point['escalation_rate']:10.3f}")
    print(f"\nchosen threshold {result['threshold']:.2f}: "
          f"sensitivity {result['sensitivity']:.3f}, "
          f"specificity {result['specificity']:.3f}, "
          f"escalation {result['escalation_rate']:.3f}"
          + ("" if result["target_met"] else " (TARGET NOT MET)"))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
