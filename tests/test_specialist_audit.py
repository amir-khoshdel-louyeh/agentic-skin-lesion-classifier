"""Specialist verdicts are traceable in the audit, not only in Part A."""

from pathlib import Path

from control.decide import receipt_ledger_row
from control.schemas import VerdictEnvelope
from control.specialists import confine_specialist

ROOT = Path(__file__).resolve().parent.parent


def _vote(cls, conf=0.8):
    return VerdictEnvelope(
        ran=True, command="python tools/ham10000_cnn.py --image i.jpg",
        exit_code=0, predicted_class=cls, confidence=conf,
        reasoning="r", uncertainty_flags=[], tool="ham10000_cnn")


def test_confined_specialist_row_is_traceable():
    off = confine_specialist(_vote("Vascular lesions"), "Melanoma",
                             ["Melanoma", "Squamous cell carcinoma"])

    row = receipt_ledger_row(off)

    assert row["tool"] == "ham10000_cnn"
    assert row["failure_code"] == "off_shortlist"
    assert row["receipt_id"] is None
    # What was dropped is part of the record, not only the fact of a drop.
    assert off.predicted_class == "Vascular lesions"
    assert off.confidence == 0.8
    assert off.is_countable() is False


def test_audit_records_specialist_verdicts():
    """The audit's specialists block lists each row, not only a count."""
    source = (ROOT / "orchestrator.py").read_text(encoding="utf-8")
    block = source.split('"specialists": {', 1)[1].split("},", 1)[0]

    assert '"verdicts": [receipt_ledger_row(v)' in block
    assert "for v in specialist_verdicts]" in block
