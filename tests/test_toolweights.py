"""The vote is weighted by measured accuracy, not counted evenly."""

import json

from control.decide import decide
from control.schemas import VerdictEnvelope
from control.triage import TriagePolicy
from control.toolweights import (DEFAULT_ACCURACY, MAX_WEIGHT, MIN_WEIGHT,
                                 canonical, load_accuracies, vote_weights,
                                 weight_for)


def _calibration(directory, name, accuracy, tool=None):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps({"tool": tool or name,
                                "metrics": {"accuracy": accuracy, "n": 240}}))
    return path


def vote(tool, cls, conf):
    return VerdictEnvelope(
        ran=True, command=f"python tools/{tool}.py --image x", exit_code=0,
        predicted_class=cls, confidence=conf)


def test_accuracies_load_from_calibration_artifacts(tmp_path):
    _calibration(tmp_path, "multimodal-fusion", 0.8375)
    _calibration(tmp_path, "isic-vit", 1.4)          # out of range: ignored
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "triage.json").write_text(json.dumps({"threshold": 0.09}))

    accuracies = load_accuracies(tmp_path)

    assert accuracies == {"multimodal_fusion": 0.8375}


def test_weights_are_bounded_accuracy(tmp_path):
    _calibration(tmp_path, "strong", 0.9)
    _calibration(tmp_path, "weak", 0.2)
    accuracies = load_accuracies(tmp_path)

    assert weight_for("strong", accuracies) == 0.9
    assert weight_for("weak", accuracies) == MIN_WEIGHT
    assert weight_for("uncalibrated", accuracies) == DEFAULT_ACCURACY
    assert max(vote_weights(accuracies).values()) <= MAX_WEIGHT
    assert canonical("isic-convnext-small") == "isic_convnext_small"


def test_weak_tool_votes_no_longer_dominate_by_number():
    """One weak malignant voice beside two strong benign votes."""
    verdicts = [vote("multimodal_fusion", "Melanocytic nevi", 0.9),
                vote("isic_convnext_small", "Melanocytic nevi", 0.9),
                vote("isic_efficientnet_b4", "Melanoma", 0.9)]
    policy = TriagePolicy(threshold=0.31)

    equal = decide(verdicts, triage_policy=policy)
    weighted = decide(verdicts, triage_policy=policy, tool_weights={
        "multimodal_fusion": 0.8375,
        "isic_convnext_small": 0.8292,
        "isic_efficientnet_b4": 0.6542,
    })

    assert round(equal["triage"]["share"], 3) == 0.333
    assert equal["decision"] == "suspicious"
    assert round(weighted["triage"]["share"], 3) == 0.282
    assert weighted["weighting"] == "accuracy"
    assert weighted["decision"] == "benign"


def test_weights_do_not_override_a_malignant_majority():
    verdicts = [vote("strong", "Squamous cell carcinoma", 0.9),
                vote("weak_a", "Squamous cell carcinoma", 0.9),
                vote("weak_b", "Melanocytic nevi", 0.9)]

    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.95),
                      tool_weights={"strong": 0.9, "weak_a": 0.5,
                                    "weak_b": 0.5})

    assert decision["decision"] == "suspicious"
    assert decision["rule"] == "malignancy_vote"


def test_shipped_calibration_covers_the_pool():
    from pathlib import Path

    from control.brain import diagnostic_pool
    from control.manifest import load_manifest

    manifest = load_manifest(Path(__file__).resolve().parent.parent
                             / "tools" / "manifest.yaml")
    pool = {canonical(name) for name in diagnostic_pool(manifest)}
    weights = vote_weights()

    assert len(pool) >= 10
    missing = pool - set(weights)
    assert not missing, sorted(missing)
    assert all(MIN_WEIGHT <= weight <= MAX_WEIGHT
               for weight in weights.values())
