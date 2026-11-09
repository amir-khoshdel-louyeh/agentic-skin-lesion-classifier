"""Doctor Q&A tool: ask a question about a completed screening round.

The tool assembles the stored evidence (report, audit receipts, effective
thresholds, calibration gates, model-power measurements) and lets the LLM
phrase a professional, cited answer. The decision is never re-decided and
no number is invented; on any backend or schema failure it returns a
deterministic fallback. Read-only: nothing is written.

Usage:
  .venv/bin/python tools/doctor_qa.py --ask "Which rule fired and why?"
  .venv/bin/python tools/doctor_qa.py --ask "..." --record 3
  .venv/bin/python tools/doctor_qa.py --ask "..." --text
  .venv/bin/python tools/doctor_qa.py --context --record 3
  .venv/bin/python tools/doctor_qa.py --sources
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.doctor_qa import (  # noqa: E402
    TOOL_NAME,
    answer,
    build_evidence,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Grounded Q&A over a completed screening round "
                    "(research use only).")
    parser.add_argument("--ask", dest="question", default=None,
                        help="Physician question to answer from evidence.")
    parser.add_argument("--record", type=int, default=None,
                        help="Record index (default: newest stored round).")
    parser.add_argument("--agent-id", default="main")
    parser.add_argument("--context", action="store_true",
                        help="Print the evidence bundle and run no LLM.")
    parser.add_argument("--sources", action="store_true",
                        help="List the evidence sources and run no LLM.")
    parser.add_argument("--text", action="store_true",
                        help="Human-readable output instead of JSON.")
    return parser


def _text_output(payload: dict) -> str:
    lines = [f"Q: {payload.get('question', '')}",
             f"Mode: {payload.get('mode')}",
             f"Decision: {(payload.get('evidence_summary') or {}).get('decision')}",
             "", payload.get("answer", "")]
    if payload.get("cites"):
        lines += ["", "Sources: " + "; ".join(payload["cites"])]
    if payload.get("missing_evidence"):
        lines += ["", "Missing evidence: " + payload["missing_evidence"]]
    return "\n".join(lines)


def main() -> int:
    args = _parser().parse_args()
    if args.context or args.sources:
        evidence = build_evidence(args.record)
        if args.sources:
            print(json.dumps({
                "status": "success",
                "tool": TOOL_NAME,
                "model_tier": "support",
                "model_executed": "evidence_bundle",
                "record_index": evidence.get("record_index"),
                "sources": evidence.get("sources", []),
                "thresholds": evidence.get("thresholds", {}),
                "research_only": True,
            }, indent=2, ensure_ascii=False))
            return 0
        print(json.dumps({
            "status": "success",
            "tool": TOOL_NAME,
            "model_tier": "support",
            "model_executed": "evidence_bundle",
            "record_index": evidence.get("record_index"),
            "evidence": evidence,
        }, indent=2, ensure_ascii=False, default=str))
        return 0
    if not args.question:
        print(json.dumps({"status": "error",
                          "message": "--ask, --context or --sources required"}))
        return 1
    payload = answer(args.question, record_index=args.record,
                     agent_id=args.agent_id)
    if args.text:
        print(_text_output(payload))
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if payload.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
