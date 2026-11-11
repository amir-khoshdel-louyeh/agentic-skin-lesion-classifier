"""Case-detail class fields are derived from the stored round report."""

import csv
import json

from tools.run_isic2019_e2e import (confusion_summary, parse_reported_classes,
                                    write_confusion_outputs)

RECEIPTS = """### Receipts (re-executed numbers only)

| # | tool | class | confidence | exit | ms | flags (tool) | flags (agent) | reliability | receipt | failure |
|---|------|-------|------------|------|----|--------------|---------------|-------------|---------|---------
| 1 | ham10000_cnn | Melanoma | 0.73 | 0 | 2400 | borderline | none | omitted | a | — |
| 2 | dermai_b0 | Melanoma | 0.71 | 0 | 2300 | none | none | omitted | b | — |
| 3 | isic_vit | Benign keratosis | 0.6 | 0 | 2100 | none | none | omitted | c | — |
"""


def _report(decision_line: str, advisory: str = "") -> str:
    return f"# Report\n\n{RECEIPTS}\n### Referee\n\n{decision_line}\n{advisory}\n"


def test_suspicious_row_keeps_the_class_the_rule_named():
    parsed = parse_reported_classes(_report(
        "- Decision: **suspicious** — borderline verdict "
        "(Benign keratosis, 0.6)",
        "- Likely class (advisory): Melanoma (confidence 0.73)"))

    assert parsed["predicted_class"] == "Benign keratosis"
    assert parsed["likely_class"] == "Melanoma"
    assert parsed["likely_confidence"] == 0.73


def test_malignancy_vote_names_its_class():
    parsed = parse_reported_classes(_report(
        "- Decision: **suspicious** — malignancy vote "
        "(Squamous cell carcinoma, 0.8064)"))

    assert parsed["predicted_class"] == "Squamous cell carcinoma"


def test_missing_class_wording_falls_back_to_the_vote_tally():
    parsed = parse_reported_classes(_report(
        "- Decision: **suspicious** — quality flagged"))

    assert parsed["predicted_class"] == "Melanoma"
    assert parsed["likely_class"] == "Melanoma"
    assert parsed["likely_confidence"] == 0.73


def test_rows_without_confidence_never_vote():
    report = _report("- Decision: **suspicious** — quality flagged")
    votes = [
        {"tool": "a", "predicted_class": "Melanoma", "confidence": None},
        {"tool": "a", "predicted_class": "Melanoma", "confidence": None},
        {"tool": "b", "predicted_class": "Benign keratosis", "confidence": 0.6},
    ]
    parsed = parse_reported_classes(report, votes)

    assert parsed["predicted_class"] == "Benign keratosis"
    assert parsed["likely_confidence"] == 0.6


def test_referee_malignancy_reason_names_the_class():
    from control.decide import decide
    from control.schemas import VerdictEnvelope

    vote = VerdictEnvelope(
        ran=True, command="python tools/isic_vit.py --image x", exit_code=0,
        predicted_class="Squamous cell carcinoma", confidence=0.86,
    )
    decision = decide([vote], borderline_threshold=0.75,
                      confidence_threshold=0.75)

    assert decision["decision"] == "suspicious"
    assert "malignancy vote (Squamous cell carcinoma, 0.86)" == decision["reason"]


def test_old_journal_rows_are_backfilled_from_their_report(tmp_path):
    report_path = tmp_path / "round_0.md"
    report_path.write_text(_report(
        "- Decision: **suspicious** — borderline verdict (Melanoma, 0.6)",
        "- Likely class (advisory): Melanoma (confidence 0.73)"),
        encoding="utf-8")
    journal = tmp_path / "run.jsonl"
    journal.write_text("\n".join(json.dumps(row) for row in [
        {"event": "run", "selected_total": 1},
        {"event": "case_done", "stem": "ISIC_1", "truth": "Melanoma",
         "decision": "suspicious", "predicted_class": None,
         "likely_class": None, "likely_confidence": None,
         "report": str(report_path), "tool_votes": []},
    ]) + "\n", encoding="utf-8")

    summary = confusion_summary(journal)
    detail = summary["case_details"][0]
    assert detail["predicted_class"] == "Melanoma"
    assert detail["likely_class"] == "Melanoma"
    assert detail["likely_confidence"] == 0.73

    write_confusion_outputs(journal)
    with (tmp_path / "run_case_details.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["Predicted class"] == "Melanoma"
    assert rows[0]["Likely class"] == "Melanoma"
    assert rows[0]["Likely confidence"] == "0.73"
