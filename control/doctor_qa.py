"""Doctor-facing Q&A grounded in machine-owned evidence.

The physician asks in free text; this module assembles the *evidence*
deterministically (stored round report, audit receipts, effective
thresholds, calibration gates and model-power measurements) and only then
asks the LLM to phrase a professional answer. The model never supplies
numbers: every value in the answer must already exist in the evidence
bundle, and the recorded decision is immutable.

Contract:
  * answer only from the evidence; say
    "Not in the record — missing evidence: <what>" otherwise;
  * cite the stored source for every factual claim;
  * never change, override or reinterpret the recorded decision;
  * research prototype: no diagnosis, treatment or prognosis.

Any LLM failure or malformed reply becomes a deterministic fallback that
restates the stored decision, receipts and thresholds. Nothing is written
to disk here — the round, audit and decision stay untouched.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from control.calibration import load_registry
from control.chat import audit_for_record, latest_report
from control.jsontext import first_json_object
from control.paths import ROOT_DIR
from control.prompts import DEFAULTS, ROLES, effective_thresholds

TOOL_NAME = "doctor-qa"
DISCLAIMER = "Research use only — not a medical diagnosis."

ANSWER_SCHEMA = (
    '{"answer": string, "cites": [string], '
    '"missing_evidence": string|null}'
)

SYSTEM_RULES = (
    "You are a clinical-screening documentation assistant for a research "
    "prototype. Answer the physician's question ONLY from the EVIDENCE "
    "below.\n"
    "- Every factual claim MUST cite a source key from the evidence "
    "(report name, receipt id, threshold field, calibration file, "
    "model-power row).\n"
    "- Use the stored numbers exactly; never invent, round differently or "
    "recompute a probability.\n"
    "- NEVER change, override or reinterpret the recorded decision, rule "
    "or thresholds. You are explaining a completed round, not re-deciding "
    "it.\n"
    "- This is not a medical device: no diagnosis, treatment, prognosis or "
    "reassurance. Do not tell the physician to ignore a referral.\n"
    "- If the question requires information that is not in the evidence, "
    "reply with exactly: \"Not in the record — missing evidence: <what>\" "
    "and set missing_evidence accordingly.\n"
    "- Professional structure: Summary, Evidence, Uncertainty, Next step "
    "(research workflow), Limits. Keep it concise and factual.\n"
    "- No web access, no outside knowledge, no speculation about the "
    "patient."
)

_RECORD_RE = re.compile(r"- Decision:\s*\*\*(\w+)\*\*\s*[—-]\s*(.+)")
_FORMULA_RE = re.compile(r"- Formula:\s*rule=(\w+)")


def latest_round_index(root: Path = ROOT_DIR) -> int | None:
    """Newest stored round by report filename (timestamped, sortable)."""
    reports = sorted((Path(root) / "report").glob("round_*.md"))
    for path in reversed(reports):
        match = re.match(r"round_(\d+)_", path.name)
        if match:
            return int(match.group(1))
    return None


def _round_entry(record_index: int, root: Path = ROOT_DIR) -> dict | None:
    entries = [e for e in audit_for_record(record_index, root)
               if e.get("event") == "round"]
    return entries[-1] if entries else None


def _thresholds(root: Path = ROOT_DIR) -> dict[str, dict[str, float]]:
    """Effective thresholds per role. Never raises (defaults on failure)."""
    out: dict[str, dict[str, float]] = {}
    for role in ROLES:
        try:
            out[role] = effective_thresholds(role)
        except Exception:  # noqa: BLE001 - invalid doctor file: state defaults
            out[role] = dict(DEFAULTS)
    return out


def _receipt_rows(audit: dict | None) -> list[dict]:
    """One row per distinct receipted tool, control-side values only."""
    if not audit:
        return []
    rows: list[dict] = []
    seen: set[str] = set()
    for session in audit.get("sessions") or []:
        for item in session.get("per_tool") or []:
            if item.get("class") is None:
                continue
            key = item.get("receipt_id") or (
                f"{item.get('tool')}|{item.get('class')}|"
                f"{item.get('confidence')}")
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "tool": item.get("tool"),
                "class": item.get("class"),
                "confidence": item.get("confidence"),
                "reliability": item.get("reliability"),
                "receipt_id": item.get("receipt_id"),
                "exit_code": item.get("exit_code"),
            })
    return rows


def _calibration_summary(root: Path) -> dict[str, dict]:
    """Gate status and headline metrics per tool (hash-checked files)."""
    summary: dict[str, dict] = {}
    for name, record in load_registry(root).items():
        gate = record.get("gate") or {}
        metrics = record.get("metrics") or {}
        mel = ((metrics.get("per_class") or {}).get("Melanoma") or {})
        summary[name] = {
            "gate_passed": bool(gate.get("passed")),
            "n": metrics.get("n"),
            "accuracy": metrics.get("accuracy"),
            "ece": metrics.get("ece"),
            "melanoma_recall": mel.get("recall"),
            "source": f"calibration/{name}.json",
        }
    return summary


def _power_summary(root: Path) -> dict[str, dict]:
    """Compact model-power rows, when the measurement report exists."""
    path = Path(root) / "report" / "model_power.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, dict] = {}
    for name, metrics in (payload.get("members") or {}).items():
        if isinstance(metrics, dict):
            out[f"member:{name}"] = {
                "accuracy": metrics.get("accuracy"),
                "balanced_accuracy": metrics.get("balanced_accuracy"),
                "melanoma_recall": metrics.get("melanoma_recall"),
                "ece": metrics.get("ece"),
                "source": "report/model_power.json",
            }
    for variant, ensemble in (payload.get("ensembles") or {}).items():
        if not isinstance(ensemble, dict):
            continue
        for key in ("metrics", "metrics_raw", "metrics_with_bias"):
            metrics = ensemble.get(key)
            if isinstance(metrics, dict):
                out[f"ensemble:{variant}:{key}"] = {
                    "accuracy": metrics.get("accuracy"),
                    "balanced_accuracy": metrics.get("balanced_accuracy"),
                    "melanoma_recall": metrics.get("melanoma_recall"),
                    "ece": metrics.get("ece"),
                    "source": "report/model_power.json",
                }
    return out


def build_evidence(record_index: int | None = None,
                   root: Path = ROOT_DIR) -> dict[str, Any]:
    """Assemble the read-only evidence bundle for one completed round."""
    root = Path(root)
    index = (record_index if record_index is not None
             else latest_round_index(root))
    evidence: dict[str, Any] = {
        "research_only": True,
        "disclaimer": DISCLAIMER,
        "record_index": index,
        "case": None,
        "round": None,
        "receipts": [],
        "quality": None,
        "critic": None,
        "thresholds": _thresholds(root),
        "calibration": _calibration_summary(root),
        "model_power": _power_summary(root),
        "sources": [],
    }
    if index is None:
        evidence["sources"].append("report/ (no completed round found)")
        return evidence
    report = latest_report(index, root)
    audit = _round_entry(index, root)
    if report is not None:
        text = report.read_text(encoding="utf-8")
        image = re.search(r"^- Image:\s*(.+)$", text, re.MULTILINE)
        metadata = re.search(r"^- Metadata:\s*(.+)$", text, re.MULTILINE)
        decision = _RECORD_RE.search(text)
        formula = _FORMULA_RE.search(text)
        evidence["case"] = {
            "image": image.group(1).strip() if image else None,
            "metadata": metadata.group(1).strip() if metadata else None,
        }
        evidence["round"] = {
            "report": report.name,
            "decision": decision.group(1).lower() if decision else None,
            "reason": decision.group(2).strip() if decision else None,
            "rule": formula.group(1) if formula else None,
            "thresholds": (audit or {}).get("thresholds"),
            "run_id": (audit or {}).get("run_id"),
        }
        evidence["sources"].append(f"report/{report.name}")
    if audit:
        evidence["receipts"] = _receipt_rows(audit)
        evidence["quality"] = {
            "verdict": (audit.get("quality") or {}).get("verdict"),
            "reasons": (audit.get("quality") or {}).get("reasons", []),
        }
        evidence["critic"] = audit.get("critic")
        if not evidence["round"]:
            evidence["round"] = {
                "report": audit.get("report"),
                "decision": audit.get("decision"),
                "reason": audit.get("reason"),
                "rule": None,
                "thresholds": audit.get("thresholds"),
                "run_id": audit.get("run_id"),
            }
        evidence["sources"].append(
            f"report/audit.jsonl (run_id={(audit.get('run_id') or '?')[:8]})")
    if evidence["calibration"]:
        evidence["sources"].append("calibration/*.json (gate records)")
    if evidence["model_power"]:
        evidence["sources"].append("report/model_power.json")
    return evidence


def build_qa_prompt(evidence: dict, question: str) -> str:
    """Evidence + one question + the locked answer rules."""
    return (
        f"{SYSTEM_RULES}\n\n"
        f"EVIDENCE (machine-owned, read-only):\n"
        f"{json.dumps(evidence, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Physician question: {(question or '').strip()}\n\n"
        "Reply with exactly one JSON object and no other text.\n"
        f"Schema: {ANSWER_SCHEMA}"
    )


def parse_answer(raw: str) -> tuple[dict | None, str]:
    """Strictly parse the LLM answer envelope. Never raises."""
    payload = first_json_object(raw)
    if payload is None:
        return None, "no JSON object in the reply"
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, "answer missing or empty"
    cites = payload.get("cites")
    if not isinstance(cites, list) or not all(
            isinstance(cite, str) for cite in cites):
        return None, "cites must be a list of strings"
    missing = payload.get("missing_evidence")
    if missing is not None and not isinstance(missing, str):
        return None, "missing_evidence must be a string or null"
    return {"answer": answer.strip(),
            "cites": [cite.strip() for cite in cites if cite.strip()],
            "missing_evidence": missing}, ""


def fallback_answer(evidence: dict, question: str,
                    note: str = "") -> dict:
    """Deterministic answer from stored fields only (no LLM)."""
    case = evidence.get("case") or {}
    round_info = evidence.get("round") or {}
    receipts = evidence.get("receipts") or []
    lines: list[str] = []
    if not round_info:
        return {
            "answer": ("Not in the record — missing evidence: no completed "
                       "screening round is stored, so there is nothing to "
                       "explain. Run a round first, then ask again."),
            "cites": [],
            "missing_evidence": "no completed round is stored",
        }
    lines.append(
        f"Summary: the recorded decision is **{round_info.get('decision')}**"
        f" — {round_info.get('reason')}"
        + (f" (rule={round_info.get('rule')})"
           if round_info.get("rule") else "")
        + ".")
    if case:
        lines.append(f"Case image: {case.get('image')}.")
    if receipts:
        rendered = "; ".join(
            f"{row['tool']}={row['class']}"
            + (f" ({row['confidence']})"
               if row.get("confidence") is not None else "")
            for row in receipts[:8])
        lines.append(f"Evidence: {len(receipts)} receipted tool(s): "
                     f"{rendered}.")
    thresholds = evidence.get("thresholds") or {}
    if thresholds:
        lines.append(
            "Thresholds in force: "
            + "; ".join(
                f"{role} borderline={values.get('borderline_threshold')}, "
                f"confidence={values.get('confidence_threshold')}, "
                f"entropy={values.get('entropy_threshold')}"
                for role, values in thresholds.items())
            + ".")
    quality = evidence.get("quality") or {}
    if quality:
        lines.append(f"Quality verdict: {quality.get('verdict')}.")
    lines.append(
        "Uncertainty: this answer restates stored evidence only; the "
        "deterministic fallback does not interpret free-text clinical "
        "questions.")
    lines.append(
        "Next step: open the stored round report and audit receipts; run a "
        "careful round or re-run the case if the question needs more "
        "evidence.")
    lines.append(
        "Not in the record — missing evidence: the part of the question "
        "that needs clinical interpretation beyond the stored fields.")
    lines.append(f"Limits: {DISCLAIMER}.")
    if note:
        lines.append(f"Fallback reason: {note}.")
    cites = [f"report/{round_info.get('report')}"]
    cites += [f"report/audit.jsonl (run_id={(round_info.get('run_id') or '')[:8]})"]
    cites += [row["receipt_id"] for row in receipts if row.get("receipt_id")]
    return {"answer": "\n".join(lines), "cites": cites,
            "missing_evidence": "clinical interpretation beyond stored "
                                "evidence"}


def answer(question: str, record_index: int | None = None,
           agent_id: str = "main",
           root: Path = ROOT_DIR) -> dict[str, Any]:
    """Answer one physician question. Never raises, never mutates evidence."""
    question = (question or "").strip()
    evidence = build_evidence(record_index, root=root)
    payload: dict[str, Any] = {
        "status": "success",
        "tool": TOOL_NAME,
        "model_tier": "support",
        "model_executed": "grounded_evidence_qa",
        "mode": "fallback",
        "question": question,
        "record_index": evidence.get("record_index"),
        "answer": "",
        "cites": [],
        "missing_evidence": None,
        "backend": None,
        "evidence_summary": {
            "decision": (evidence.get("round") or {}).get("decision"),
            "reason": (evidence.get("round") or {}).get("reason"),
            "rule": (evidence.get("round") or {}).get("rule"),
            "quality": (evidence.get("quality") or {}).get("verdict"),
            "receipts": len(evidence.get("receipts") or []),
            "report": (evidence.get("round") or {}).get("report"),
        },
        "sources": evidence.get("sources", []),
        "uncertainty_flags": [],
        "disclaimer": DISCLAIMER,
    }
    if not question:
        payload["status"] = "error"
        payload["message"] = "Empty question."
        return payload
    raw = ""
    try:
        from skin_agent import last_backend, run_openclaw_cli  # noqa: E402

        response = run_openclaw_cli(build_qa_prompt(evidence, question),
                                    agent_id=agent_id, show_command=False)
        raw = "\n".join(item.get("text", "")
                        for item in (response.get("payloads") or []))
        payload["backend"] = last_backend(agent_id)
    except Exception as exc:  # noqa: BLE001 - fallback, never crash
        result = fallback_answer(evidence, question,
                                 note=f"agent backend unavailable: "
                                      f"{str(exc)[:120]}")
        payload.update(result)
        return payload
    parsed, error = parse_answer(raw)
    if parsed is None:
        result = fallback_answer(evidence, question,
                                 note=f"LLM answer rejected: {error}")
        payload.update(result)
        return payload
    payload.update(parsed)
    payload["mode"] = "llm"
    if not payload["cites"]:
        payload["uncertainty_flags"] = ["no_cites"]
    return payload
