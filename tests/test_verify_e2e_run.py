"""The e2e verifier catches broken reports, caches and evidence gaps."""

import csv
import json
from pathlib import Path

from tools.verify_e2e_run import verify_run

RID = "a" * 64
OTHER_RID = "c" * 64
SHA = "b" * 64
REPORT_NAME = "round_0_fixture.md"

REPORT = """# Medical Screening Report (research use only)

- Image: case.jpg
- Image sha256: {sha}

## Part A — Decision source (machine, authoritative)

### Receipts (re-executed numbers only)

| # | tool | class | confidence | exit | ms | flags (tool) | flags (agent) | reliability | receipt | failure |
|---|------|-------|------------|------|----|--------------|---------------|-------------|---------|---------
| 1 | ham10000_cnn | Melanoma | 0.73 | 0 | 2400 | none | none | omitted | {rid} | — |
| 2 | ham10000_cnn | Melanoma | 0.73 | 0 | {cached_ms} | none | none | omitted | {cached_receipt} | — |
| 3 | isic_vit | — | — | — | — | tool_failed | none | unknown | — | {failure_code} |

- Tool executions: 3 row(s) — 1 executed, 1 cached from an identical earlier execution, 1 failed/rejected.

### Tool failures (control)

| isic_vit | vram | VRAM guard: need 2.0 GB |

### Referee

- Decision: **suspicious** — borderline verdict (Melanoma, 0.73)

Coverage: the eight ISIC2019 diagnoses.
Research use only — not a medical diagnosis.
"""


def _fixture(tmp_path: Path, *, cached_ms: str = "0",
             cached_receipt: str = RID, failure_code: str = "vram",
             segmentation: dict | None = None, journal: bool = True,
             csv_rows: int = 1):
    report_path = tmp_path / REPORT_NAME
    report_path.write_text(REPORT.format(
        sha=SHA, rid=RID, cached_ms=cached_ms,
        cached_receipt=cached_receipt, failure_code=failure_code),
        encoding="utf-8")

    event = {
        "event": "round",
        "report": REPORT_NAME,
        "provenance": {"image_sha256": SHA},
        "receipts": [{"receipt_id": RID, "tool": "ham10000-cnn",
                      "duration_ms": 2400}],
        "tool_failures": [{"tool": "isic_vit", "code": "vram",
                           "message": "VRAM guard"}],
        "abcde": {"risk_band": "low", "score": 1.0},
        "segmentation": (segmentation if segmentation is not None else
                         {"available": True, "iou": 0.9,
                          "metrics": {"area_fraction": 0.2},
                          "error": ""}),
        "decision": "suspicious",
        "timings": {},
    }
    audit = tmp_path / "audit.jsonl"
    audit.write_text(json.dumps(event) + "\n", encoding="utf-8")

    state = tmp_path / "run.jsonl"
    if journal:
        done = {
            "event": "case_done",
            "stem": "ISIC_1",
            "truth": "Melanoma",
            "decision": "suspicious",
            "predicted_class": "Melanoma",
            "likely_class": "Melanoma",
            "likely_confidence": 0.73,
            "report": str(report_path),
            "tool_votes": [],
            "completed_at": "2026-12-01T10:00:00+00:00",
        }
        state.write_text("\n".join(json.dumps(row) for row in [
            {"event": "run", "selected_total": 1}, done,
        ]) + "\n", encoding="utf-8")

    details = tmp_path / "run_case_details.csv"
    with details.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Case", "Ground truth", "Decision", "Predicted class",
                         "Likely class", "Likely confidence", "Tool votes"])
        for index in range(csv_rows):
            writer.writerow([f"ISIC_{index + 1}", "Melanoma", "suspicious",
                             "Melanoma", "Melanoma", "0.73", ""])
    return state, audit


def _labels(result):
    return {name for name, ok, _ in result["results"] if not ok}


def test_a_clean_run_passes(tmp_path):
    state, audit = _fixture(tmp_path)

    result = verify_run(state, audit, min_cases=1, require_cache=True,
                        require_segmentation=True)

    assert result["ok"], result["failures"]
    assert result["stats"]["cached_rows"] == 1
    assert result["stats"]["failure_codes"] == {"vram": 1}


def test_failed_row_without_a_code_is_rejected(tmp_path):
    state, audit = _fixture(tmp_path, failure_code="—")

    result = verify_run(state, audit)

    assert not result["ok"]
    assert any("failed-rows-carry-a-code" in name
               for name in _labels(result))


def test_cache_must_prove_an_earlier_execution(tmp_path):
    state, audit = _fixture(tmp_path, cached_receipt=OTHER_RID)

    result = verify_run(state, audit)

    assert not result["ok"]
    assert any("cache-proves-earlier-execution" in name
               for name in _labels(result))


def test_missing_segmentation_block_is_rejected(tmp_path):
    state, audit = _fixture(tmp_path)

    # Remove the segmentation block from the audit event.
    events = [json.loads(line) for line in
              audit.read_text(encoding="utf-8").splitlines()]
    events[0].pop("segmentation")
    audit.write_text("\n".join(json.dumps(e) for e in events) + "\n",
                     encoding="utf-8")

    result = verify_run(state, audit)

    assert not result["ok"]
    assert any("audit-records-segmentation" in name
               for name in _labels(result))


def test_unavailable_segmentation_needs_an_error(tmp_path):
    state, audit = _fixture(
        tmp_path, segmentation={"available": False, "iou": None,
                                "metrics": {}, "error": ""})

    result = verify_run(state, audit, require_segmentation=True)

    assert not result["ok"]
    labels = _labels(result)
    assert any("segmentation-failure-explained" in name for name in labels)
    assert any("segmentation-available" in name for name in labels)


def test_min_cases_and_csv_are_enforced(tmp_path):
    state, audit = _fixture(tmp_path, csv_rows=0)

    result = verify_run(state, audit, min_cases=2)

    assert not result["ok"]
    labels = _labels(result)
    assert "min-cases" in labels
    assert any("one-row-per-case" in name for name in labels)


def test_missing_journal_is_reported_not_raised(tmp_path):
    result = verify_run(tmp_path / "absent.jsonl")

    assert result["ok"] is False
    assert "journal" in result["failures"][0]
