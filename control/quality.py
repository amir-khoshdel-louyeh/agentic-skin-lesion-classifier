"""Quality Agent (plan.tmp §2.1 — chain step 1, LLM thinker).

Toolkit (installed skills): `quality-gate`, `preprocess`,
`abcde-analyzer` (read-only context). The agent decides itself whether
the image is good enough (pass), cleans it with preprocess 0..n times
by its own judgment (cleaned), or passes it forward with flags
(flagged). No blur threshold lives in code.

Output: short JSON + text — `pass|cleaned|flagged` + reasons, citing
the tool JSON it saw. Never diagnoses; never stops the round: a
`flagged` image flows forward with its flag, and a tool crash is
`no-evidence` for that check, never an abort. Invalid output fails
safe to `flagged` (forward with flag), never to a stop.

Control-side evidence (`gate_evidence`): the orchestrator already runs the
deterministic `quality-gate` before this step, so its numbers are handed to
the agent instead of leaving the agent to reproduce them. That keeps the
single-writer rule the rest of the pipeline follows — control produces the
numbers, the model only judges — and it removes the step a small local
model gets wrong most often (running the command and quoting the JSON
back). It is still EVIDENCE, never a decision: the agent alone chooses
pass/cleaned/flagged, and no blur threshold lives in code. The gate's flags
reach the critic independently, so an unusable or wrong Quality verdict can
never hide that evidence.
"""

from __future__ import annotations

import json
import re as _re
from pathlib import Path

from control.jsontext import first_json_object
from control.paths import ROOT_DIR

QUALITY_TOOLKIT: tuple[str, ...] = (
    "quality-gate",
    "preprocess",
    "abcde-analyzer",
)

QUALITY_SCHEMA = (
    '{"verdict": "pass|cleaned|flagged", "reasons": [string], '
    '"cites": [string], "cleaned_image": string|null}'
)

VALID_VERDICTS = ("pass", "cleaned", "flagged")

# Fresh-session repair attempts after the first reply fails to parse, so a
# weak local model gets three chances to emit the JSON verdict without
# unbounded LLM spend. Two keeps the worst case at three sessions.
MAX_REPAIR_RETRIES = 2

# Fail-safe cite written ONLY by parse_quality() on unparseable or
# schema-violating replies. run_quality() treats a verdict carrying
# exactly this cite as "parse failed" and grants one repair retry;
# anything else (including a genuine `flagged`) is final.
FAILSAFE_CITE = "fail-safe: unparseable or schema-violating reply"

# The mandatory report footer belongs to the RENDERER, not the verdict.
# The locked system prompt used to ask for it, so models appended it to
# `reasons`, where it landed in Part A and in every downstream brief.
_FOOTER_RE = _re.compile(
    r"research use only\s*[—–-]?\s*not a medical diagnosis\.?",
    _re.IGNORECASE,
)


def _strip_footer(text: str) -> str:
    return _FOOTER_RE.sub("", text or "").strip(" .;—–-")


def gate_cite(gate_evidence: dict, label: str = "") -> str:
    """Canonical, machine-owned rendering of the quality gate result.

    `label` distinguishes the gate run on the ACTIVE image (after cleaning)
    from the gate run on the original, so Part A never shows two anonymous
    measurements of two different files.
    """
    prefix = "quality_gate" + (f"@{label}" if label else "")
    return prefix + ": " + json.dumps({
        "quality_pass": gate_evidence.get("passed"),
        "flags": gate_evidence.get("flags", []),
        "metrics": gate_evidence.get("metrics", {}),
        "tool_error": gate_evidence.get("error") or None,
    }, ensure_ascii=False, sort_keys=True)


def quality_binds(quality: dict, active_gate: dict) -> bool:
    """May a round end `benign` on this image? Control decides, not prose.

    The gate that ran on the ACTIVE image binds — the same bytes the
    receipts were executed against. An agent `flagged` verdict no longer
    blocks benign by itself: in a live round the Quality agent flagged an
    image whose gate passed ("blur_variance 484.86 may indicate soft focus,
    but the tool did not flag it"), and a judgement vetoing a passing
    measurement is exactly the single-writer leak this module exists to
    close. The verdict is still recorded in Part A.

    A gate that did not run (no `passed` value) binds: absence of a
    measurement is not permission. `quality` is accepted for the call
    sites and kept in the record, not consulted here.
    """
    return not active_gate.get("passed", False)


def bind_quality_to_gate(quality: dict, gate: dict | None) -> dict:
    """Make the round's quality verdict follow the gate that measured it.

    The Quality role is text-only: it cannot see the image, so every flag
    it raises is an inference from numbers control already produced, and
    in the 2026-12-01 sweeps it flagged every single round ("cannot
    verify blur without processing the image"). That text is handed to
    the Brain and to every diagnostic session as a limitation, so a
    judgement with no measured basis was steering diagnosis on images the
    gate had passed.

      gate passes -> `pass`; an agent `flagged` is kept as
                     `agent_verdict`/`agent_reasons` in the record.
      gate fails  -> `flagged` with the gate's own flags; an agent `pass`
                     cannot clear a measured defect.
      `cleaned`   -> untouched: the cleaned copy is validated (offered
                     path + re-gate) downstream and a rejected clean
                     falls back to the gate verdict there.

    Returns a copy; the agent's own words stay readable in the record.
    """
    out = dict(quality or {})
    agent_verdict = out.get("verdict")
    if agent_verdict not in VALID_VERDICTS:
        out["verdict"] = "flagged"
        return out
    if agent_verdict == "cleaned":
        return out
    gate = gate or {}
    passed = bool(gate.get("passed"))
    flags = [str(f) for f in (gate.get("flags") or [])]
    if passed and agent_verdict == "flagged":
        out["agent_verdict"] = "flagged"
        out["agent_reasons"] = list(out.get("reasons") or [])
        out["verdict"] = "pass"
        out["reasons"] = [
            "control gate passed on the active image (no blur, exposure, "
            "clipping or resolution flag); the agent's flag cited no "
            "measured defect"
        ]
        return out
    if not passed and agent_verdict == "pass":
        out["agent_verdict"] = "pass"
        out["agent_reasons"] = list(out.get("reasons") or [])
        out["verdict"] = "flagged"
        out["reasons"] = [
            "control gate failed: "
            + (", ".join(flags) if flags else "gate error with no flags")
        ]
        return out
    return out


def _release_llm() -> None:
    """Best-effort LLM unload after a session (sequential GPU)."""
    try:
        from control.vram import unload_ollama as _unload
        _unload()
    except Exception:
        pass


def build_quality_repair_prompt(raw: str,
                                  reasons: list[str] | None = None,
                                  gate_evidence: dict | None = None
                                  ) -> str:
    defect = ("Specifically: " + "; ".join(str(r)[:200] for r in reasons)
              if reasons else
              "It was not a valid quality verdict.")
    # The retry used to be sent WITHOUT the gate evidence, so a model that
    # misread the first prompt could only fail the same way twice.
    evidence = ("\nControl-side evidence (authoritative, cite it):\n"
                + gate_cite(gate_evidence) + "\n"
                if gate_evidence else "")
    return (
        "Your previous reply was rejected. " + defect + " Reply ONCE more "
        "with exactly one JSON object, no other text: " + QUALITY_SCHEMA +
        evidence +
        "\nPrevious reply:\n" + (raw or "").strip()[:2000]
    )


def build_quality_prompt(record: dict, role_text: str, toolkit_text: str,
                          gate_evidence: dict | None = None) -> str:
    """Prompt the Quality Agent with case + role + toolkit (+ gate numbers).

    `gate_evidence` is the control-side `quality_gate` result the
    orchestrator already collected; see the module docstring for why it is
    handed over. It is evidence, never a decision.
    """
    metadata = json.dumps(record.get("metadata", {}), ensure_ascii=False)
    if gate_evidence:
        evidence_block = (
            "Control-side quality_gate result (authoritative, read-only "
            "evidence — cite it):\n"
            + json.dumps({
                "quality_pass": gate_evidence.get("passed"),
                "flags": gate_evidence.get("flags", []),
                "metrics": gate_evidence.get("metrics", {}),
                "tool_error": gate_evidence.get("error") or None,
            }, ensure_ascii=False)
            + "\n\n"
        )
        source = ("judge only from the control-side result below")
    else:
        evidence_block = (
            "No control-side result was collected for this case: run the "
            "`quality-gate` line below and judge from its JSON.\n\n"
        )
        source = ("judge only from the tool JSON you get back")
    # Design note (verified live 2026-10-16 with qwen3:8b): the previous
    # wording opened with `Case image: <path>` and asked the agent to
    # "assess this image's quality". A local text-only model read that as a
    # vision task, invented a description of the lesion, and answered with
    # dermatological prose or even a web_search call — never the verdict.
    # Stating the no-image boundary up front, presenting the path only as a
    # command argument, and spelling out the three verdict meanings yields
    # valid, evidence-grounded verdicts (flagged on a blurry case, pass on a
    # clean one).
    return (
        f"{role_text}\n"
        "Decide the image-quality verdict for this case.\n\n"
        "You have no image capability. You must never look at the image, "
        f"describe it, or search the web for it — {source}.\n\n"
        f"Case file (a path argument for the commands below — you cannot see "
        f"its contents): {record.get('image_path')}\n"
        f"Case metadata (context only, never for diagnosis): {metadata}\n\n"
        f"{evidence_block}"
        "Optional cleanup — run a line EXACTLY as written only if YOU decide "
        f"cleaning is worthwhile (0..n times):\n{toolkit_text}\n\n"
        "VERDICT MEANINGS (pick exactly one):\n"
        '- "pass": good enough as-is.\n'
        '- "flagged": usable with its flag. Use this whenever anything is '
        "uncertain OR whenever you did NOT run the preprocess line.\n"
        '- "cleaned": ONLY if you actually ran the preprocess line and hold '
        "its exact --output path; report that path.\n"
        "Never name a disease and never give a malignancy judgment. Do NOT "
        "call any tool other than the lines above, and do NOT write medical "
        "commentary.\n\n"
        "You MUST reply with exactly one JSON object and no other text.\n"
        "Schema: " + QUALITY_SCHEMA
    )


def parse_quality(raw: str, gate_evidence: dict | None = None) -> dict:
    """Strict-parse a Quality Agent reply. Never raises.

    Fail-safe is always `flagged` (flows forward with its flag): malformed
    JSON, schema violations, missing cites, or a `cleaned` claim without
    a `cleaned_image` path all become `flagged` with the defect recorded.
    Nothing here may stop the round.

    `gate_evidence` (the control-side quality_gate result) makes the
    verdict auditable: its numbers are attached as `control_cites` so
    Part A never depends on model prose, and a `pass` on an image the
    deterministic gate failed is overridden to `flagged`.
    """

    def flagged(*reasons: str) -> dict:
        return {
            "verdict": "flagged",
            "reasons": [str(r)[:300] for r in reasons] or ["invalid output"],
            "cites": [FAILSAFE_CITE],
            "cleaned_image": None,
        }

    payload = first_json_object(raw)
    if payload is None:
        return flagged("no JSON object in Quality Agent reply")
    verdict = payload.get("verdict")
    if verdict not in VALID_VERDICTS:
        return flagged(f"invalid verdict {verdict!r}: "
                       "must be pass|cleaned|flagged")
    reasons = payload.get("reasons")
    cites = payload.get("cites")
    if not isinstance(reasons, list) or not reasons or not all(
            isinstance(r, str) and r.strip() for r in reasons):
        return flagged("quality verdict without reasons")
    if not isinstance(cites, list) or not cites or not all(
            isinstance(c, str) and c.strip() for c in cites):
        return flagged("quality verdict without cites")
    cleaned_image = payload.get("cleaned_image")
    if cleaned_image is not None and not (
            isinstance(cleaned_image, str) and cleaned_image.strip()):
        return flagged("invalid cleaned_image: must be a path or null")
    if verdict == "cleaned" and cleaned_image is None:
        return flagged("claimed cleaned without a cleaned_image path")
    result = {
        "verdict": verdict,
        "reasons": [_strip_footer(str(r))[:300] for r in reasons
                    if _strip_footer(str(r))],
        "cites": [_strip_footer(str(c))[:300] for c in cites
                  if _strip_footer(str(c))],
        "cleaned_image": cleaned_image,
    }
    if not result["reasons"] or not result["cites"]:
        return flagged("verdict lost its reasons/cites after footer removal")
    if gate_evidence:
        result["control_cites"] = [gate_cite(gate_evidence)]
        failed = not gate_evidence.get("passed")
        if result["verdict"] == "pass" and failed:
            gate_flags = ",".join(gate_evidence.get("flags") or []) or "none"
            result["verdict"] = "flagged"
            result["reasons"].insert(
                0, f"Control gate failed ({gate_flags}) — agent 'pass' "
                   "overridden by the deterministic gate")
    return result


def _payload_text(response) -> str:
    """Agent reply text from an OpenClaw payload list, else a JSON dump."""
    if isinstance(response, dict) and response.get("payloads"):
        return "\n".join(item.get("text", "")
                         for item in response["payloads"])
    return json.dumps(response, ensure_ascii=False)


def run_quality(record: dict, toolkit_text: str,
                agent_id: str = "main",
                gate_evidence: dict | None = None) -> dict:
    """Run one Quality Agent session. Never raises, never stops the round.

    Backend failure, missing role files, or invalid output all become a
    `flagged` verdict that flows forward — the round continues.

    `gate_evidence` (optional) is the control-side `quality_gate` result
    handed to the agent as read-only evidence; the agent still decides.
    """
    from control.prompts import load_role  # lazy: file layout dependency

    try:
        role_text = load_role("quality")
    except Exception as exc:  # noqa: BLE001 - flag, don't crash
        return {
            "verdict": "flagged",
            "reasons": [f"quality role unavailable: {str(exc)[:150]}"],
            "cites": ["fail-safe: role prompt failed to load"],
            "cleaned_image": None,
        }
    from skin_agent import run_openclaw_cli  # lazy: CLI-only dependency

    try:
        response = run_openclaw_cli(
            build_quality_prompt(record, role_text, toolkit_text,
                                 gate_evidence=gate_evidence),
            agent_id=agent_id, show_command=False)
    except Exception as exc:  # noqa: BLE001 - advisory role only
        return {
            "verdict": "flagged",
            "reasons": [f"quality backend unavailable: {str(exc)[:150]}"],
            "cites": ["fail-safe: agent backend failed"],
            "cleaned_image": None,
        }
    raw = _payload_text(response)
    result = parse_quality(raw, gate_evidence=gate_evidence)
    # Up to MAX_REPAIR_RETRIES fresh sessions on parse failure; the first
    # valid verdict wins, and whatever the last attempt produced (valid or
    # fail-safe flagged) is final and flows forward.
    for _ in range(MAX_REPAIR_RETRIES):
        if result["cites"] != [FAILSAFE_CITE]:
            break
        try:
            retry_response = run_openclaw_cli(
                build_quality_repair_prompt(raw, result.get("reasons", []),
                                            gate_evidence=gate_evidence),
                agent_id=agent_id, show_command=False)
        except Exception:  # noqa: BLE001 - keep the last fail-safe
            break
        raw = _payload_text(retry_response)
        result = parse_quality(raw, gate_evidence=gate_evidence)
    _release_llm()
    return result


def resolve_cleaned_image(record: dict, quality: dict,
                          root: Path = ROOT_DIR,
                          expected: str | Path | None = None
                          ) -> Path | None:
    """Path to the cleaned image downstream sessions should use, or None.

    Only a `cleaned` verdict whose `cleaned_image` is exactly the path the
    round OFFERED (when `expected` is given) and exists on disk qualifies.
    A model-authored path is not evidence: without this check a session
    could point the round at any file on the machine — another case's
    image included. Anything else returns None so the round keeps the
    original image (the plan.tmp §2.1 `cleaned` hand-off).
    """
    if quality.get("verdict") != "cleaned":
        return None
    candidate = quality.get("cleaned_image")
    if not isinstance(candidate, str) or not candidate.strip():
        return None
    path = Path(candidate).expanduser()
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        return None
    if expected is not None:
        want = Path(str(expected)).expanduser()
        if not want.is_absolute():
            want = root / want
        if path.resolve() != want.resolve():
            return None
    return path


def control_side_clean(record: dict, gate_evidence: dict, *,
                       steps: str = "hair", timeout: int = 300,
                       runner=None, gate=None) -> tuple[Path | None, dict]:
    """Cleaned image when the gate failed and the agent did not clean.

    The Quality Agent owns the clean-or-not judgment, but the 16-case
    sweep showed it never exercised it: 11 blurry images went forward
    untouched and every downstream tool voted on a frame the gate had
    already rejected.

    Steps default to `hair` only. Measured on the ten flagged images of
    that sweep, `hair,denoise` cuts the gate's blur variance 5-10x
    (20.0 -> 3.8, 30.2 -> 5.4) because denoise smooths lesion texture,
    so denoise is exactly wrong for an image already rejected as blurry;
    hair inpainting leaves sharpness roughly intact (20.0 -> 19.0,
    60.3 -> 61.5).

    The cleaned copy is accepted ONLY when the gate passes on it; a
    still-failed copy is never handed to the sessions (it measured worse
    in 4 of 10 cases). Either way the attempt and both gate results are
    recorded, which is what turns "no preprocessing was performed" into
    actionable evidence. It supplies evidence, never a verdict: the
    agent's `flagged` stands, so a round cleaned this way cannot end
    `benign`. Returns (path, info); path is None unless accepted.
    """
    import subprocess
    import sys
    import time as _time

    from control.manifest import cleaned_output_path
    from control.paths import resolve

    output = cleaned_output_path(record)
    info: dict = {
        "applied": False,
        "source": "control fallback (gate failed, agent did not clean)",
        "tool": "preprocess",
        "steps": steps,
        "exit_code": None,
        "duration_ms": 0,
        "image": str(record.get("image_path") or ""),
        "output": str(output),
        "accepted": False,
        "error": "",
        "gate_before": {"passed": gate_evidence.get("passed"),
                        "flags": list(gate_evidence.get("flags") or [])},
        "gate_after": None,
    }
    if gate is None:
        from control.guard import run_guard

        gate = run_guard
    cmd = [sys.executable, str(resolve("tools/preprocess.py")),
           "--image", str(resolve(str(record.get("image_path")))),
           "--output", str(output), "--steps", steps]
    started = _time.perf_counter()
    try:
        if runner is None:
            from control.paths import ROOT_DIR

            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=timeout, cwd=str(ROOT_DIR))
        else:
            proc = runner(cmd, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - evidence, not crash
        info["duration_ms"] = int((_time.perf_counter() - started) * 1000)
        info["error"] = f"preprocess failed to run: {str(exc)[:200]}"
        return None, info
    info["duration_ms"] = int((_time.perf_counter() - started) * 1000)
    info["exit_code"] = getattr(proc, "returncode", None)
    if info["exit_code"] != 0:
        detail = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "")
                  or "exit!=0")
        info["error"] = str(detail).strip()[-200:]
        return None, info
    try:
        payload = json.loads(getattr(proc, "stdout", "") or "{}")
        if isinstance(payload, dict):
            info["hair_pixels_inpainted"] = payload.get("hair_pixels_inpainted")
            info["steps_applied"] = payload.get("steps_applied")
    except (TypeError, ValueError):
        pass
    cleaned = Path(str(output))
    if not cleaned.is_file():
        info["error"] = (
            f"preprocess reported success but wrote no file: {output}")
        return None, info
    after = gate(str(cleaned))
    info["gate_after"] = after
    if not after.get("passed", False):
        flags = ",".join(after.get("flags") or []) or "unknown"
        info["error"] = f"cleaned image still fails the gate: {flags}"
        return None, info
    info["applied"] = True
    info["accepted"] = True
    return cleaned, info


def quality_line(quality: dict) -> str:
    """One-line audit/report rendering: verdict + cited reasons."""
    verdict = quality.get("verdict", "flagged")
    reasons = "; ".join(quality.get("reasons", [])[:3])
    cleaned = quality.get("cleaned_image")
    extra = f" → {cleaned}" if verdict == "cleaned" and cleaned else ""
    agent = quality.get("agent_verdict")
    if agent and agent != verdict:
        # The control gate owns the verdict; the agent's own call stays
        # visible so a reader can see where the two disagreed.
        reasons += f" (agent said {agent})"
    return f"Quality: {verdict}{extra} — {reasons}"
