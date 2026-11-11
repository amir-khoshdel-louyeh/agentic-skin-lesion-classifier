"""Audit a finished ISIC2019 end-to-end sweep against the receipt contract.

Run this AFTER `tools/run_isic2019_e2e.py` has produced a journal (a full
sweep or an intentional partial one):

    .venv/bin/python tools/verify_e2e_run.py \
        --state report/isic2019_challenge_test_e2e.jsonl --min-cases 4

What it checks, per completed case:
  1. the stored report exists and is a two-part report with the mandatory
     research-use footer;
  2. the receipt table parses and every re-executed row carries a receipt
     id, exit code and duration;
  3. a `tool_failed` row always names a failure code (no silent failure);
  4. a cached row (ms = 0) reuses the receipt id of a non-cached row for
     the same tool in the same report — i.e. it really is an earlier
     execution, not a shortcut;
  5. the `- Tool executions:` counters agree with the table;
  6. the audit round event carries matching receipt hashes, the ABCDE
     support evidence and the segmentation block;
  7. the case-details CSV has a predicted and a likely class.

Optional strictness:
  --require-cache           fail unless at least one row was cached
  --require-segmentation    fail unless segmentation was available

The summary also prints per-class recall (reported class == ground truth)
and a truth x output confusion matrix, taking the reported class from the
same derivation the case-details CSV uses.

Exit code 0 only when every check passes; 1 otherwise (2 on bad input).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from control.eval import DX_TO_CLASS  # noqa: E402

DEFAULT_STATE = ROOT_DIR / "report" / "isic2019_challenge_test_e2e.jsonl"
DEFAULT_AUDIT = ROOT_DIR / "report" / "audit.jsonl"

FOOTER = "Research use only — not a medical diagnosis."
RECEIPT_COLUMNS = 11
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DECISION_RE = re.compile(
    r"^- Decision: \*\*(benign|suspicious|inconclusive)\*\*", re.MULTILINE)
IMAGE_SHA_RE = re.compile(r"^- Image sha256: ([0-9a-f]{64})$", re.MULTILINE)
EXECUTIONS_RE = re.compile(
    r"^- Tool executions: (?P<rows>\d+) row\(s\) — "
    r"(?P<executed>\d+) executed, "
    r"(?P<cached>\d+) cached from an identical earlier execution, "
    r"(?P<failed>\d+) failed/rejected\.", re.MULTILINE)
DECISIONS = ("benign", "suspicious", "inconclusive")


def _fail(message: str) -> None:
    raise ValueError(message)


def read_journal(path: Path) -> tuple[dict, list[dict]]:
    if not path.is_file():
        _fail(f"journal not found: {path}")
    entries: list[dict] = []
    for number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except ValueError as exc:
            _fail(f"invalid journal JSON on line {number}: {exc}")
    if not entries or entries[0].get("event") != "run":
        _fail(f"not a recognised run journal: {path}")
    done = [e for e in entries if e.get("event") == "case_done"]
    return entries[0], done


def audit_rounds(path: Path) -> dict[str, dict]:
    """report filename -> round audit event (latest wins)."""
    rounds: dict[str, dict] = {}
    if not path.is_file():
        return rounds
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        name = event.get("report")
        if isinstance(name, str) and event.get("event") == "round":
            rounds[name] = event
    return rounds


def parse_receipt_rows(text: str) -> list[dict]:
    rows: list[dict] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != RECEIPT_COLUMNS:
            continue
        if not cells[0].isdigit():
            continue
        rows.append({
            "index": int(cells[0]),
            "tool": cells[1],
            "class": cells[2],
            "confidence": cells[3],
            "exit": cells[4],
            "ms": cells[5],
            "flags_tool": cells[6],
            "flags_agent": cells[7],
            "reliability": cells[8],
            "receipt": cells[9],
            "failure": cells[10],
        })
    return rows


def _check_table(report: str, rows: list[dict], name: str,
                 results: list, failures: list[str]) -> None:
    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append((f"{name}:{label}", ok, detail))
        if not ok:
            failures.append(f"{name}: {label} {detail}".strip())

    check("receipt-table-parses", bool(rows),
          f"no {RECEIPT_COLUMNS}-column receipt rows "
          "(report may predate the failure column)")
    if not rows:
        return
    counters = EXECUTIONS_RE.search(report)
    check("executions-line-present", counters is not None)
    cached_rows = [r for r in rows if r["ms"] == "0"]
    failed_rows = [r for r in rows if r["failure"] not in ("", "—")]
    check("failed-rows-carry-a-code",
          all(r["failure"] not in ("", "—")
              for r in rows if "tool_failed" in r["flags_tool"]),
          str([r["tool"] for r in rows
               if "tool_failed" in r["flags_tool"]
               and r["failure"] in ("", "—")]))
    check("row-durations-well-formed",
          all(r["ms"] in ("—", "") or r["ms"].isdigit() for r in rows),
          str([r["ms"] for r in rows
               if r["ms"] not in ("—", "") and not r["ms"].isdigit()]))
    if counters:
        expected = {
            "rows": len(rows),
            "cached": len(cached_rows),
            "failed": len(failed_rows),
            "executed": len(rows) - len(cached_rows) - len(failed_rows),
        }
        actual = {key: int(counters.group(key)) for key in expected}
        check("executions-match-table", expected == actual,
              f"line={actual} table={expected}")
    check("failed-section-rendered",
          not failed_rows or "### Tool failures (control)" in report)
    # A cached row must point at a receipt a real execution produced.
    for row in cached_rows:
        same_tool = [r for r in rows
                     if r["tool"] == row["tool"] and r["ms"] != "0"]
        check(f"cache-proves-earlier-execution:{row['tool']}",
              any(r["receipt"] == row["receipt"] for r in same_tool),
              f"no non-cached row with receipt {row['receipt']}")
    for row in rows:
        if row["receipt"] == "—":
            continue
        check(f"receipt-id:{row['index']}", bool(HEX64.match(row["receipt"])),
              row["receipt"])
        check(f"row-exit-code:{row['index']}", row["exit"].isdigit(), row["exit"])


def _check_audit(event: dict | None, report: str, rows: list[dict],
                 name: str, results: list, failures: list[str],
                 require_segmentation: bool) -> None:
    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append((f"{name}:{label}", ok, detail))
        if not ok:
            failures.append(f"{name}: {label} {detail}".strip())

    check("audit-round-event", event is not None, "no matching report event")
    if event is None:
        return
    receipts = event.get("receipts") or []
    check("audit-receipts", all(HEX64.match(str(r.get("receipt_id") or ""))
                                for r in receipts),
          str([r.get("receipt_id") for r in receipts][:3]))
    receipt_ids = {str(r.get("receipt_id")) for r in receipts}
    table_ids = {r["receipt"] for r in rows if r["receipt"] != "—"}
    check("audit-matches-report-receipts", table_ids <= receipt_ids,
          f"report-only ids={sorted(table_ids - receipt_ids)[:2]}")
    failed_rows = [r for r in rows if r["failure"] not in ("", "—")]
    audited_failures = event.get("tool_failures") or []
    check("audit-records-every-failure",
          len(audited_failures) == len(failed_rows),
          f"audit={len(audited_failures)} report={len(failed_rows)}")
    check("audit-records-abcde", isinstance(event.get("abcde"), dict),
          "missing abcde evidence")
    segmentation = event.get("segmentation")
    check("audit-records-segmentation", isinstance(segmentation, dict),
          "missing segmentation block")
    if isinstance(segmentation, dict):
        if require_segmentation:
            check("segmentation-available", bool(segmentation.get("available")),
                  str(segmentation.get("error") or "unavailable"))
        if segmentation.get("available"):
            check("segmentation-metrics",
                  bool(segmentation.get("metrics"))
                  and segmentation.get("iou") is not None,
                  "available but no metrics/iou")
        else:
            check("segmentation-failure-explained",
                  bool(segmentation.get("error")), "no error recorded")
    sha = IMAGE_SHA_RE.search(report)
    provenance = event.get("provenance") or {}
    if sha:
        check("audit-image-sha",
              provenance.get("image_sha256") == sha.group(1),
              f"audit={provenance.get('image_sha256')} report={sha.group(1)}")


def _check_csv(state: Path, done: list[dict], results: list,
               failures: list[str]) -> None:
    path = state.with_name(f"{state.stem}_case_details.csv")

    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append((f"csv:{label}", ok, detail))
        if not ok:
            failures.append(f"csv: {label} {detail}".strip())

    check("case-details-exist", path.is_file(), str(path))
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check("one-row-per-case", len(rows) == len(done),
          f"csv={len(rows)} journal={len(done)}")
    check("predicted-class-populated",
          all((r.get("Predicted class") or "").strip() for r in rows),
          str([r.get("Case") for r in rows
               if not (r.get("Predicted class") or "").strip()]))
    check("likely-class-populated",
          all((r.get("Likely class") or "").strip() for r in rows),
          str([r.get("Case") for r in rows
               if not (r.get("Likely class") or "").strip()]))


def verify_run(state: Path = DEFAULT_STATE, audit: Path | None = DEFAULT_AUDIT,
               min_cases: int = 1, require_cache: bool = False,
               require_segmentation: bool = False) -> dict:
    """Run every check; never raises for a failing round (returns a report)."""
    results: list[tuple[str, bool, str]] = []
    failures: list[str] = []
    warnings: list[str] = []
    state = Path(state)

    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append((label, ok, detail))
        if not ok:
            failures.append(f"{label} {detail}".strip())

    try:
        header, done = read_journal(state)
    except ValueError as exc:
        return {"ok": False, "results": [("journal", False, str(exc))],
                "failures": [str(exc)], "warnings": [],
                "stats": {}, "error": str(exc)}

    check("min-cases", len(done) >= min_cases,
          f"completed {len(done)} < required {min_cases}")
    rounds = audit_rounds(Path(audit)) if audit else {}
    total_rows = cached = 0
    codes: Counter = Counter()
    decisions: Counter = Counter()
    durations: list[float] = []

    for entry in done:
        name = Path(str(entry.get("report") or "")).name
        stem = entry.get("stem")
        report_path = Path(str(entry.get("report") or ""))
        check(f"{stem}:report-exists", report_path.is_file(), str(report_path))
        if not report_path.is_file():
            continue
        report = report_path.read_text(encoding="utf-8")
        check(f"{stem}:part-a", "## Part A — Decision source" in report)
        check(f"{stem}:receipts-section", "### Receipts" in report)
        check(f"{stem}:research-footer", FOOTER in report)
        decision = DECISION_RE.search(report)
        check(f"{stem}:decision", decision is not None
              and decision.group(1) in DECISIONS)
        if decision:
            decisions[decision.group(1)] += 1
        rows = parse_receipt_rows(report)
        _check_table(report, rows, stem, results, failures)
        total_rows += len(rows)
        cached += sum(1 for r in rows if r["ms"] == "0")
        codes.update(r["failure"] for r in rows
                     if r["failure"] not in ("", "—"))
        _check_audit(rounds.get(name), report, rows, stem, results, failures,
                     require_segmentation)
        completed = entry.get("completed_at")
        if completed:
            try:
                from datetime import datetime

                durations.append(datetime.fromisoformat(completed).timestamp())
            except ValueError:
                warnings.append(f"{stem}: unparseable completed_at")

    if require_cache:
        check("cache-was-exercised", cached > 0,
              "no cached receipt row in the run")
    _check_csv(state, done, results, failures)

    # Per-class recall and a truth x output confusion matrix. The output
    # label follows the referee: a benign round reports its majority class,
    # a suspicious/inconclusive round reports that decision. The class is
    # the same value the case-details CSV carries, via the runner's own
    # derivation, so the verifier and the CSV cannot disagree.
    from tools.run_isic2019_e2e import entry_classes

    class_names = list(DX_TO_CLASS.values())
    outputs = [*class_names, "suspicious", "inconclusive"]
    matrix = {truth: {output: 0 for output in outputs}
              for truth in class_names}
    hits: Counter = Counter()
    per_class: Counter = Counter()
    for entry in done:
        stem = entry.get("stem")
        truth = entry.get("truth")
        if truth not in class_names:
            warnings.append(
                f"{stem}: truth {truth!r} is outside the eight-class taxonomy "
                "and is excluded from recall/confusion")
            continue
        classes = entry_classes(entry)
        predicted = classes.get("predicted_class")
        decision = entry.get("decision")
        if decision == "benign":
            if predicted not in class_names:
                failures.append(
                    f"{stem}: benign decision without a valid class")
                continue
            output = str(predicted)
        elif decision in ("suspicious", "inconclusive"):
            output = str(decision)
        else:
            failures.append(
                f"{stem}: decision {decision!r} is not classifiable")
            continue
        matrix[truth][output] += 1
        per_class[truth] += 1
        hits[truth] += int(predicted == truth)

    per_class_recall = {
        cls: {"hits": hits[cls], "n": per_class[cls],
              "recall": (round(hits[cls] / per_class[cls], 4)
                         if per_class[cls] else None)}
        for cls in class_names
    }
    total = sum(per_class.values())
    gaps = sorted(b - a for a, b in zip(durations, durations[1:])
                  if 0 < b - a < 3600)
    stats = {
        "cases": len(done),
        "selected_total": header.get("selected_total", len(done)),
        "receipt_rows": total_rows,
        "cached_rows": cached,
        "failure_codes": dict(codes),
        "decisions": dict(decisions),
        "median_case_seconds": (round(statistics.median(gaps), 1)
                                if gaps else None),
        "per_class_recall": per_class_recall,
        "reported_class_accuracy": (round(sum(hits.values()) / total, 4)
                                    if total else None),
    }
    return {"ok": not failures, "results": results,
            "failures": failures, "warnings": warnings, "stats": stats,
            "confusion": {"rows": class_names, "columns": outputs,
                          "counts": matrix},
            "error": None}


def _print_analysis(result: dict) -> None:
    """Human-readable per-class recall and confusion tables."""
    stats = result.get("stats") or {}
    recall = stats.get("per_class_recall") or {}
    if recall:
        print()
        print("Per-class recall (reported class == ground truth):")
        for cls in DX_TO_CLASS.values():
            row = recall.get(cls) or {}
            count = row.get("n") or 0
            if not count:
                print(f"  {cls:24s} {'-':>7s} {'n/a':>6s}")
                continue
            print(f"  {cls:24s} {row.get('hits', 0):3d}/{count:<3d} "
                  f"{row.get('recall', 0.0):6.3f}")
        accuracy = stats.get("reported_class_accuracy")
        if accuracy is not None:
            print(f"  {'reported-class accuracy':24s} {'':>7s} "
                  f"{accuracy:6.3f}")

    confusion = result.get("confusion") or {}
    if not confusion:
        return
    codes = {name: code for code, name in DX_TO_CLASS.items()}
    codes.update({"suspicious": "SUSP", "inconclusive": "INC"})
    columns = confusion["columns"]
    print()
    print("Confusion (truth / output):")
    print("  " + f"{'':14s}" + "".join(
        f"{codes.get(col, col[:4]):>6s}" for col in columns))
    for truth in confusion["rows"]:
        counts = confusion["counts"][truth]
        print("  " + f"{codes.get(truth, truth[:14]):<14s}" + "".join(
            f"{counts[col]:>6d}" for col in columns))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify a finished end-to-end run against the receipt "
                    "and evidence contract.")
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE,
                        help="Run journal written by run_isic2019_e2e.py")
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT,
                        help="Audit JSONL (default: report/audit.jsonl)")
    parser.add_argument("--min-cases", type=int, default=1,
                        help="Minimum completed cases required")
    parser.add_argument("--require-cache", action="store_true",
                        help="Fail unless a cached receipt row was reused")
    parser.add_argument("--require-segmentation", action="store_true",
                        help="Fail unless segmentation evidence was available")
    args = parser.parse_args(argv)

    result = verify_run(args.state, args.audit, args.min_cases,
                        args.require_cache, args.require_segmentation)
    for name, ok, detail in result["results"]:
        print(("PASS " if ok else "FAIL ") + name
              + (f" — {detail}" if detail and not ok else ""))
    for warning in result["warnings"]:
        print("WARN " + warning)
    _print_analysis(result)
    print()
    print("Stats: " + json.dumps(result["stats"], sort_keys=True))
    if result["ok"]:
        print(f"E2E verification PASSED ({len(result['results'])} checks).")
        return 0
    print(f"E2E verification FAILED ({len(result['failures'])} failures).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
