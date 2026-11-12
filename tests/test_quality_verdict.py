"""The round's quality verdict follows the gate, not the text-only role."""

from pathlib import Path

from control.decide import build_report
from control.quality import (bind_quality_to_gate, quality_binds,
                             quality_line)

ROOT = Path(__file__).resolve().parent.parent


def _decision():
    return {"decision": "benign", "reason": "weighted majority",
            "rule": "weighted_majority", "verdicts_counted": 3,
            "distinct_tools": 3}


def test_agent_flag_on_a_passing_gate_does_not_survive():
    """The Quality role cannot see the image; control measured none."""
    bound = bind_quality_to_gate(
        {"verdict": "flagged",
         "reasons": ["no image content analyzed; cannot verify blur"],
         "cites": ["quality_gate: {...}"]},
        {"passed": True, "flags": [], "metrics": {"blur_variance": 124.62}},
    )

    assert bound["verdict"] == "pass"
    assert bound["agent_verdict"] == "flagged"
    assert bound["agent_reasons"] == [
        "no image content analyzed; cannot verify blur"]
    assert "control gate passed" in " ".join(bound["reasons"])


def test_agent_pass_cannot_clear_a_failed_gate():
    bound = bind_quality_to_gate(
        {"verdict": "pass", "reasons": ["looks fine"], "cites": []},
        {"passed": False, "flags": ["blurry", "clipped"], "metrics": {}},
    )

    assert bound["verdict"] == "flagged"
    assert bound["agent_verdict"] == "pass"
    assert "blurry, clipped" in " ".join(bound["reasons"])


def test_agreement_is_left_alone():
    agreed = bind_quality_to_gate(
        {"verdict": "flagged", "reasons": ["gate failed: blurry"]},
        {"passed": False, "flags": ["blurry"], "metrics": {}},
    )

    assert agreed["verdict"] == "flagged"
    assert "agent_verdict" not in agreed


def test_cleaned_is_validated_elsewhere():
    cleaned = bind_quality_to_gate(
        {"verdict": "cleaned", "cleaned_image": "/tmp/x.jpg", "reasons": []},
        {"passed": False, "flags": ["blurry"], "metrics": {}},
    )

    assert cleaned["verdict"] == "cleaned"


def test_unparseable_verdict_fails_safe_to_flagged():
    bound = bind_quality_to_gate({"verdict": "maybe", "reasons": []},
                                 {"passed": True, "flags": []})

    assert bound["verdict"] == "flagged"


def test_quality_line_shows_both_calls():
    line = quality_line({
        "verdict": "pass", "agent_verdict": "flagged",
        "reasons": ["control gate passed on the active image"],
    })

    assert line.startswith("Quality: pass")
    assert "(agent said flagged)" in line


def test_part_a_records_the_agent_call():
    report = build_report(
        record={"image_path": "case.jpg", "metadata": {}},
        verdicts=[], decision=_decision(),
        quality={"verdict": "pass", "agent_verdict": "flagged",
                 "agent_reasons": ["cannot verify blur"],
                 "reasons": ["control gate passed on the active image"]},
    )
    part_a = report.split("## Part A", 1)[1].split("## Part B", 1)[0]

    assert "Quality (agent's own call)" in part_a
    assert "cannot verify blur" in part_a


def test_quality_binding_still_follows_the_gate():
    """The verdict text changed; what blocks a benign call did not."""
    assert quality_binds({"verdict": "flagged"}, {"passed": True}) is False
    assert quality_binds({"verdict": "pass"}, {"passed": False}) is True


def test_orchestrator_applies_the_binding():
    source = (ROOT / "orchestrator.py").read_text(encoding="utf-8")

    assert "quality = bind_quality_to_gate(quality, guard)" in source
