"""Doctor Q&A grounding checks (stdlib only, no LLM/network).

Locks in: the evidence bundle comes from stored report + audit + calibration
+ power artefacts; the LLM may only phrase that evidence; a malformed reply
falls back to a deterministic answer that restates the decision; and asking
never mutates the audit trail.
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import control.doctor_qa as qa  # noqa: E402


def _write_case(root: Path) -> Path:
    (root / "report").mkdir(parents=True, exist_ok=True)
    report = root / "report" / "round_7_20260101_000000.md"
    report.write_text(
        "# Medical Screening Report (research use only)\n\n"
        "- Image: dataset/ISIC2019_test/ISIC_0000000.jpg\n"
        '- Metadata: {"age": 55, "sex": "female"}\n'
        "- Run id: abc12345\n\n"
        "## Part A\n\n"
        "- Decision: **suspicious** — borderline verdict "
        "(Melanocytic nevi, 0.7171)\n"
        "- Formula: rule=borderline_flag (verdicts counted: 2, "
        "distinct tools: 2)\n",
        encoding="utf-8")
    audit = {
        "event": "round",
        "record_index": 7,
        "run_id": "abc12345",
        "decision": "suspicious",
        "reason": "borderline verdict (Melanocytic nevi, 0.7171)",
        "quality": {"verdict": "flagged", "reasons": ["blur"]},
        "critic": {"sustained": False, "reasons": []},
        "thresholds": {"borderline_threshold": 0.75,
                       "confidence_threshold": 0.75,
                       "entropy_threshold": 0.9},
        "sessions": [{
            "n": 1,
            "per_tool": [
                {"tool": "isic_vit", "class": "Melanocytic nevi",
                 "confidence": 0.7171, "reliability": "omitted",
                 "receipt_id": "a" * 64, "exit_code": 0},
                {"tool": "ham10000_cnn", "class": "Melanoma",
                 "confidence": 0.5123, "reliability": "omitted",
                 "receipt_id": "b" * 64, "exit_code": 0},
            ],
        }],
        "report": report.name,
    }
    (root / "report" / "audit.jsonl").write_text(
        json.dumps(audit) + "\n", encoding="utf-8")
    return report


def test_doctor_qa_checks():
    failures = []

    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name
              + (f" — {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    with tempfile.TemporaryDirectory(prefix="doctor_qa_") as tmp:
        root = Path(tmp)
        report = _write_case(root)
        audit_path = root / "report" / "audit.jsonl"
        before = audit_path.read_bytes()

        # 1. Evidence bundle is built from stored artefacts, read-only.
        evidence = qa.build_evidence(None, root=root)
        check("evidence-latest-index", evidence["record_index"] == 7,
              str(evidence["record_index"]))
        check("evidence-decision",
              evidence["round"]["decision"] == "suspicious")
        check("evidence-rule", evidence["round"]["rule"] == "borderline_flag")
        check("evidence-receipts", len(evidence["receipts"]) == 2,
              str(evidence["receipts"]))
        check("evidence-receipt-values",
              {r["class"] for r in evidence["receipts"]}
              == {"Melanocytic nevi", "Melanoma"})
        check("evidence-quality", evidence["quality"]["verdict"] == "flagged")
        check("evidence-thresholds",
              evidence["thresholds"]["orchestrator"]["borderline_threshold"]
              == 0.75)
        check("evidence-sources",
              f"report/{report.name}" in evidence["sources"])
        check("evidence-readonly", audit_path.read_bytes() == before)

        # 2. Prompt carries the locked rules and the evidence.
        prompt = qa.build_qa_prompt(evidence, "Which rule fired?")
        check("prompt-cites-rule", "Every factual claim MUST cite" in prompt)
        check("prompt-immutable", "NEVER change" in prompt)
        check("prompt-missing-rule", "Not in the record" in prompt)
        check("prompt-has-decision", "borderline_flag" in prompt)
        check("prompt-no-web", "No web access" in prompt)

        # 3. Llm answer is parsed and returned with its cites.
        import skin_agent

        original = skin_agent.run_openclaw_cli
        skin_agent.run_openclaw_cli = lambda *a, **k: {"payloads": [{
            "text": json.dumps({
                "answer": "Summary: the referee fired borderline_flag.",
                "cites": [report.name, "a" * 16],
                "missing_evidence": None,
            })}], "meta": {"agentMeta": {"provider": "test",
                                        "model": "fake"}}}
        try:
            payload = qa.answer("Which rule fired?", root=root)
            check("llm-mode", payload["mode"] == "llm", str(payload))
            check("llm-answer", "borderline_flag" in payload["answer"])
            check("llm-cites", payload["cites"][0] == report.name,
                  str(payload["cites"]))
            check("llm-backend",
                  str(payload.get("backend", "")).startswith(
                      "openclaw agent=main"), str(payload.get("backend")))
            check("llm-readonly", audit_path.read_bytes() == before)

            # 4. Malformed reply -> deterministic fallback, decision stated.
            skin_agent.run_openclaw_cli = lambda *a, **k: {
                "payloads": [{"text": "not json at all"}]}
            fallback = qa.answer("Why refer?", root=root)
            check("fallback-mode", fallback["mode"] == "fallback",
                  str(fallback))
            check("fallback-decision",
                  "**suspicious**" in fallback["answer"]
                  and "borderline_flag" in fallback["answer"],
                  fallback["answer"][:200])
            check("fallback-cites", bool(fallback["cites"]))
            check("fallback-missing",
                  bool(fallback["missing_evidence"]))
            check("fallback-disclaimer",
                  "not a medical diagnosis" in fallback["answer"])
            check("fallback-readonly", audit_path.read_bytes() == before)

            # 5. Empty question is an error, never a fabricated answer.
            empty = qa.answer("   ", root=root)
            check("empty-question", empty["status"] == "error")
        finally:
            skin_agent.run_openclaw_cli = original

        # 6. No stored round -> explicit missing evidence, not a guess.
        with tempfile.TemporaryDirectory(prefix="doctor_qa_empty_") as empty_tmp:
            none = qa.build_evidence(None, root=Path(empty_tmp))
            check("no-round-index", none["record_index"] is None)
            import skin_agent as empty_agent

            original = empty_agent.run_openclaw_cli

            def _dead_backend(*args, **kwargs):
                raise RuntimeError("no backend")

            empty_agent.run_openclaw_cli = _dead_backend
            try:
                no_round = qa.answer("What was the decision?",
                                     root=Path(empty_tmp))
            finally:
                empty_agent.run_openclaw_cli = original
            check("no-round-fallback",
                  no_round["mode"] == "fallback"
                  and no_round["missing_evidence"]
                  == "no completed round is stored",
                  str(no_round.get("missing_evidence")))
            check("no-round-answer",
                  "no completed screening round" in no_round["answer"])

        # 7. The evidence bundle is valid JSON (CLI contract).
        encoded = json.dumps(evidence, default=str)
        check("evidence-json", json.loads(encoded)["record_index"] == 7)

    assert not failures, f"{len(failures)} failures: {failures}"
