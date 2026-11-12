"""Triage scores malignancy separately from the class hypothesis."""

import json

from control.decide import decide
from control.schemas import VerdictEnvelope
from control.triage import (MALIGNANT_CLASSES, TriagePolicy, load_policy,
                            malignant_share, triage_of, winner_share)


def vote(tool, cls, conf, flags=()):
    return VerdictEnvelope(
        ran=True, command=f"python tools/{tool}.py --image x", exit_code=0,
        predicted_class=cls, confidence=conf,
        uncertainty_flags=list(flags))


def test_malignant_share_is_confidence_weighted():
    assert MALIGNANT_CLASSES == {"Melanoma", "Squamous cell carcinoma",
                                "Basal cell carcinoma"}
    assert malignant_share([vote("a", "Melanoma", 0.9),
                            vote("b", "Melanocytic nevi", 0.9)]) == 0.5
    assert malignant_share([vote("a", "Melanoma", 0.9),
                            vote("b", "Melanocytic nevi", 0.9)],
                           weights={1: 3.0}) == 0.25
    assert malignant_share([]) is None


def test_winner_share_counts_tools_not_confidence():
    winner, share = winner_share([vote("a", "Melanocytic nevi", 0.51),
                                  vote("b", "Melanocytic nevi", 0.52),
                                  vote("c", "Melanoma", 0.99)])
    assert winner == "Melanocytic nevi"
    assert round(share, 4) == round(2 / 3, 4)


def test_one_borderline_tool_no_longer_escalates_a_clear_majority():
    """The rule that produced 15 suspicious in 16 cases."""
    verdicts = [vote("a", "Melanocytic nevi", 0.93),
                vote("b", "Melanocytic nevi", 0.91),
                vote("c", "Benign keratosis", 0.88, flags=("borderline",))]

    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.5))

    assert decision["decision"] == "benign"
    assert decision["rule"] == "weighted_majority"
    assert decision["triage"]["share"] == 0.0
    assert decision["triage"]["band"] == "benign"


def test_single_tool_keeps_the_strict_borderline_rule():
    decision = decide([vote("a", "Melanocytic nevi", 0.95,
                            flags=("borderline",))],
                      triage_policy=TriagePolicy(threshold=0.5))

    assert decision["decision"] == "suspicious"
    assert decision["rule"] == "borderline_flag"


def test_malignant_share_escalates_below_a_majority():
    verdicts = [vote("a", "Melanoma", 0.9),
                vote("b", "Benign keratosis", 0.9),
                vote("c", "Melanocytic nevi", 0.9)]

    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.3))

    assert decision["rule"] == "malignancy_share"
    assert decision["decision"] == "suspicious"
    assert "0.33" in decision["reason"]


def test_malignant_majority_escalates_even_with_a_high_threshold():
    verdicts = [vote("a", "Squamous cell carcinoma", 0.9),
                vote("b", "Squamous cell carcinoma", 0.85),
                vote("c", "Melanocytic nevi", 0.9)]

    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.9))

    assert decision["rule"] == "malignancy_vote"
    assert "malignancy majority" in decision["reason"]


def test_split_evidence_escalates():
    verdicts = [vote("a", "Melanocytic nevi", 0.9),
                vote("b", "Benign keratosis", 0.9),
                vote("c", "Dermatofibroma", 0.9)]

    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.9))

    assert decision["rule"] == "evidence_split"
    assert decision["decision"] == "suspicious"


def test_quality_flag_still_binds_the_decision():
    verdicts = [vote("a", "Melanocytic nevi", 0.97),
                vote("b", "Melanocytic nevi", 0.95)]

    decision = decide(verdicts, quality_flagged=True,
                      triage_policy=TriagePolicy(threshold=0.5))

    assert decision["rule"] == "quality_flagged"
    assert decision["decision"] == "suspicious"


def test_policy_loads_from_disk_and_rejects_bad_values(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"threshold": 0.42, "n": 1234,
                                "sensitivity": 0.91, "specificity": 0.8,
                                "target_sensitivity": 0.95,
                                "source": "test"}))
    policy = load_policy(good)
    assert policy.threshold == 0.42 and policy.n == 1234
    assert policy.achieved_sensitivity == 0.91

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"threshold": 1.7}))
    assert load_policy(bad).threshold == TriagePolicy().threshold
    assert load_policy(tmp_path / "missing.json").source == "default"


def test_shipped_calibration_is_sane():
    policy = load_policy()
    assert 0.0 < policy.threshold <= 1.0
    assert policy.n is not None and policy.n >= 1000
    assert policy.members


def test_split_vote_yields_candidates_and_an_ambiguous_class():
    verdicts = [vote("a", "Melanocytic nevi", 0.9),
                vote("b", "Benign keratosis", 0.9),
                vote("c", "Dermatofibroma", 0.9)]

    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.9))

    assert decision["class_ambiguous"] is True
    assert [c["class"] for c in decision["class_candidates"]] == [
        "Melanocytic nevi", "Benign keratosis", "Dermatofibroma"]
    assert decision["class_candidates"][0]["share"] == round(1 / 3, 4)


def test_majority_class_is_not_flagged_ambiguous():
    verdicts = [vote("a", "Melanocytic nevi", 0.9),
                vote("b", "Melanocytic nevi", 0.9),
                vote("c", "Benign keratosis", 0.9)]

    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.9))

    assert decision["class_ambiguous"] is False
    assert decision["class_candidates"][0]["share"] == round(2 / 3, 4)


def test_report_names_the_class_alternatives():
    from control.decide import build_report

    verdicts = [vote("a", "Vascular lesions", 0.6),
                vote("b", "Basal cell carcinoma", 0.6),
                vote("c", "Squamous cell carcinoma", 0.6)]
    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.9))
    record = {"image_path": "case.jpg", "metadata": {}, "truth": "Vascular lesions"}

    report = build_report(record, verdicts, decision, include_part_b=False)

    assert "Class hypothesis: not separable" in report
    assert "top-2: Vascular lesions 0.33, Basal cell carcinoma 0.33" in report


def test_report_shows_triage_alongside_the_class_vote():
    from control.decide import build_report

    verdicts = [vote("a", "Melanocytic nevi", 0.93),
                vote("b", "Melanocytic nevi", 0.91)]
    decision = decide(verdicts, triage_policy=TriagePolicy(threshold=0.5))
    record = {"image_path": "case.jpg", "metadata": {}, "truth": "Melanocytic nevi"}

    report = build_report(record, verdicts, decision, include_part_b=False)

    assert "- Triage (control): malignant share=0.00" in report
    assert "winner share=1.00" in report
    assert "- Decision: **benign**" in report
