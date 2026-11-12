"""Malignancy triage: a score of its own, separate from the class vote.

The referee used to escalate on ANY single borderline flag or low-confidence
verdict. With ~10 tools per round one outlier always fired, so the 16-case
sweep of 2026-12-01 returned 15 `suspicious` against 1 `benign` — a screener
that escalates everything carries no triage signal.

Triage asks a different question from "which class won": what share of the
counted evidence points at a malignancy (melanoma or SCC)? The share is
confidence-weighted over the distinct tools that actually voted, and it is
compared against a threshold calibrated for a fixed malignant-class
(melanoma, SCC, BCC) sensitivity
(`calibration/triage.json`, written by `tools/calibrate_triage.py`). The
class hypothesis keeps its own weighted majority, so Part A can show both:
how suspicious the case is, and what the best class guess is.

Control owns this layer. Nothing here reads agent prose, and the policy is
not doctor-editable: a sensitivity target is a locked-layer decision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from control.paths import ROOT_DIR
from control.schemas import VerdictEnvelope

# Every ISIC2019 class that is malignant and must never end a round as
# `benign`. Melanoma and SCC were the original pair; BCC was added on
# 2026-12-01 after the calibrated triage let a basal-cell case come out
# benign, a regression the old escalate-everything behaviour had masked.
MALIGNANT_CLASSES = frozenset({"Melanoma", "Squamous cell carcinoma",
                               "Basal cell carcinoma"})

CALIBRATION_PATH = ROOT_DIR / "calibration" / "triage.json"

# Until a calibration file exists the policy stays conservative: more than
# half of the weighted evidence must point at a malignancy to escalate on
# the score alone. `load_policy` prefers the fitted value.
DEFAULT_THRESHOLD = 0.6


@dataclass(frozen=True)
class TriagePolicy:
    """A calibrated malignant-share threshold plus its provenance."""

    threshold: float = DEFAULT_THRESHOLD
    target_sensitivity: float | None = None
    achieved_sensitivity: float | None = None
    specificity: float | None = None
    n: int | None = None
    members: tuple[str, ...] = ()
    source: str = "default"
    fitted_at: str = ""

    def as_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "target_sensitivity": self.target_sensitivity,
            "achieved_sensitivity": self.achieved_sensitivity,
            "specificity": self.specificity,
            "n": self.n,
            "members": list(self.members),
            "source": self.source,
            "fitted_at": self.fitted_at,
        }


def load_policy(path: Path | str | None = None) -> TriagePolicy:
    """Fitted policy from disk, else the conservative default. Never raises."""
    target = Path(path) if path is not None else CALIBRATION_PATH
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        threshold = float(payload["threshold"])
    except (OSError, ValueError, KeyError, TypeError):
        return TriagePolicy()
    if not 0.0 < threshold <= 1.0:
        return TriagePolicy()
    return TriagePolicy(
        threshold=threshold,
        target_sensitivity=payload.get("target_sensitivity"),
        achieved_sensitivity=payload.get("sensitivity"),
        specificity=payload.get("specificity"),
        n=payload.get("n"),
        members=tuple(payload.get("members") or ()),
        source=str(payload.get("source") or "calibration/triage.json"),
        fitted_at=str(payload.get("fitted_at") or ""),
    )


def malignant_share(verdicts: list[VerdictEnvelope],
                    weights: dict[int, float] | None = None
                    ) -> float | None:
    """Confidence-weighted share of the evidence naming MEL or SCC.

    Confidence is the tool's own `confidence_score`, so a loud outlier
    contributes more than a whisper — but only over the tools that voted,
    never over the tools that stayed silent. Returns None without votes.
    """
    weights = weights or {}
    malignant = 0.0
    total = 0.0
    for index, verdict in enumerate(verdicts):
        confidence = verdict.confidence
        if confidence is None:
            continue
        mass = float(confidence) * weights.get(index, 1.0)
        total += mass
        if verdict.predicted_class in MALIGNANT_CLASSES:
            malignant += mass
    if total <= 0:
        return None
    return malignant / total


def winner_share(verdicts: list[VerdictEnvelope],
                 weights: dict[int, float] | None = None) -> tuple[str | None, float]:
    """Majority class and the fraction of tool weight behind it."""
    weights = weights or {}
    tally: dict[str, float] = {}
    for index, verdict in enumerate(verdicts):
        if verdict.predicted_class is None:
            continue
        tally[verdict.predicted_class] = (
            tally.get(verdict.predicted_class, 0.0) + weights.get(index, 1.0))
    if not tally:
        return None, 0.0
    winner = max(tally, key=tally.get)
    total = sum(tally.values())
    return winner, (tally[winner] / total if total else 0.0)


def leader_class(verdicts: list[VerdictEnvelope]) -> str | None:
    """Leading class over distinct tools, one vote per tool.

    Used by the session budget ("did the newest session change the top")
    and display code; the referee's own weighted tally stays in decide().
    """
    best: dict[str, VerdictEnvelope] = {}
    for verdict in verdicts:
        if not verdict.is_countable():
            continue
        name = verdict.tool or (verdict.command or "").split()[-1]
        if name not in best or (verdict.confidence or 0.0) > (
                best[name].confidence or 0.0):
            best[name] = verdict
    tally: dict[str, float] = {}
    for verdict in best.values():
        if verdict.predicted_class is None:
            continue
        tally[verdict.predicted_class] = (
            tally.get(verdict.predicted_class, 0.0) + 1.0)
    return max(tally, key=tally.get) if tally else None


def triage_of(verdicts: list[VerdictEnvelope],
              weights: dict[int, float] | None = None,
              policy: TriagePolicy | None = None) -> dict:
    """Display/decision evidence for one round's counted verdicts."""
    policy = policy or load_policy()
    share = malignant_share(verdicts, weights)
    winner, share_of_tools = winner_share(verdicts, weights)
    band = ("malignant" if share is not None and share >= policy.threshold
            else "benign")
    return {
        "share": share,
        "threshold": policy.threshold,
        "band": band,
        "winner": winner,
        "winner_share": share_of_tools,
        "target_sensitivity": policy.target_sensitivity,
        "source": policy.source,
    }
