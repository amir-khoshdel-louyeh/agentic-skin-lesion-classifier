"""Orchestrator round loop (Phase 3, proposal.tmp Sections 4/8).

One record at a time: sequential isolated agents, receipt-only voting,
one-way escalation, Markdown report + JSONL audit. No diagnostic tools
here — control only.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.runner import run_session
from control.artifacts import enforce_manifest
from control.confidence import ENTROPY_ENV
from control.critic import run_critic
from control.decide import (RULE_DILEMMA, append_audit, build_report, decide,
                       receipt_ledger_row, reliability_of)
from control.specialists import (advocate_brief, confine_specialist,
                                   shortlist)
from control.guard import run_guard
from control.brain import (MAX_SESSIONS, diagnostic_pool, receipt_summary,
                       run_brain_step, run_specialist_briefs,
                       session_context_note, session_tools)
from control.budget import stop_reason as session_budget_stop
from control.triage import leader_class
from control.manifest import (cleaned_output_path, load_manifest,
                              render_subset_for_case)
from control.paths import resolve, startup_path_check
from control.prompts import effective_thresholds
from control.quality import (QUALITY_TOOLKIT, bind_quality_to_gate,
                             control_side_clean, gate_cite, quality_binds,
                             quality_line, resolve_cleaned_image, run_quality)
from control.toolweights import vote_weights
from control.observability import append_event, event, new_run_id
from control.router import format_segmentation_line, run_abcde, run_segmentation
from control.schemas import VerdictEnvelope
from control.tooljson import (classify_tool_failure, parse_tool_json,
                              tool_failure_detail)
from skin_agent import last_backend


def file_sha256(path) -> str:
    """Content hash for provenance (empty string when unreadable)."""
    import hashlib

    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return ""


def _text_sha256(text: str) -> str:
    """SHA-256 of UTF-8 text for the receipt ledger."""
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def quality_evidence(gate: dict | None) -> str:
    """Gate verdict in words plus bare measurements, for the prompts.

    Agents cannot be trusted to compare a metric with its threshold: in
    the 2026-12-01 sweep the Quality agent read "blur_variance=124.62"
    against "blur_threshold=10.02" as failing and flagged a sharp image
    in almost every round, steering every later session with a false
    limitation. Pass/fail is control's call, so control states it, and
    the threshold itself is not handed over — only what was measured.
    """
    gate = gate or {}
    flags = list(gate.get("flags") or [])
    verdict = "PASS" if gate.get("passed") else (
        "FAIL (" + ", ".join(flags) + ")" if flags else "FAIL")
    metrics = {k: v for k, v in (gate.get("metrics") or {}).items()
               if k != "blur_threshold"}
    return (", quality_gate verdict=" + verdict
            + ", quality_gate flags=" + json.dumps(flags)
            + ", quality measurements=" + json.dumps(metrics, sort_keys=True))


FAILURE_CODES = (
    "bad_command", "image_mismatch", "not_in_pool", "image_missing",
    "unreadable_image", "exec_failed", "timeout", "tool_error", "vram",
    "weights_missing", "invalid_json", "no_evidence", "bad_agent_output",
    "agent_error", "off_shortlist",
)


def load_record(prompt_file: Path, index: int) -> dict:
    records = yaml.safe_load(prompt_file.read_text(encoding="utf-8"))
    if index < 0 or index >= len(records):
        raise IndexError("record_index out of range")
    return records[index]


def _materialize_receipt(receipt: dict, claimed: VerdictEnvelope,
                         cmd_text: str, *, cached: bool) -> VerdictEnvelope:
    """Build a success envelope from control-side receipt values.

    `receipt` holds only re-executed values, never agent text, so the same
    builder serves a fresh execution and a cache hit: numbers, flags and
    receipt id are identical by construction and only the duration and
    the `cached` marker differ. Reliability is still judged against THIS
    claim, so one session's exact quote never covers another's.
    """
    actual_cls = receipt["predicted_class"]
    actual_conf = receipt["confidence"]
    claimed_conf = claimed.confidence
    drift = (None if claimed_conf is None or actual_conf is None
             else abs(float(actual_conf) - float(claimed_conf)))
    if drift is None:
        reliability = "omitted"
    elif drift <= 0.01:
        reliability = "exact"
    elif drift <= 0.05:
        reliability = "rounded"
    else:
        reliability = "fabricated"
    # A class the agent named that the tool did not produce is its own
    # integrity signal. Display only: agent text never moves the verdict.
    if claimed.predicted_class and actual_cls \
            and claimed.predicted_class != actual_cls:
        reliability = "class_mismatch"
    flags = list(dict.fromkeys(
        list(receipt["flags"])
        + (["disagreement"] if drift is not None and drift > 0.01 else [])))
    note = (f"{claimed.reasoning} [control: agent said "
            f"{claimed.predicted_class}/{claimed_conf}; "
            f"reliability={reliability}"
            + ("; cached=identical inputs already executed this round"
               if cached else "")
            + "]")
    return VerdictEnvelope(
        ran=True,
        command=cmd_text,
        commands=[cmd_text],
        exit_code=receipt["exit_code"],
        receipt_id=receipt["receipt_id"],
        command_sha256=receipt["command_sha256"],
        image_sha256=receipt["image_sha256"],
        stdout_sha256=receipt["stdout_sha256"],
        tool=receipt["tool"],
        duration_ms=0 if cached else receipt["duration_ms"],
        predicted_class=actual_cls,
        confidence=actual_conf,
        reasoning=note,
        uncertainty_flags=flags,
        agent_flags=list(claimed.uncertainty_flags),
        cached=cached,
    )


def verify_receipt(
    claimed: VerdictEnvelope,
    record: dict,
    manifest,  # control.manifest.Manifest
    timeout: int = 300,
    command: str | None = None,
    runner=None,
    cache: dict | None = None,
) -> VerdictEnvelope:
    """Re-execute the claimed command control-side. Self-reported receipts
    are NOT trusted: mismatch => ran=False (no evidence). Only commands
    of the form `python tools/<ready-tool>.py --image <record image>
    [--metadata ...]` are eligible; anything else is rejected outright.

    `command` overrides the envelope's primary command, so one session's
    1..n commands can each be receipted (see verify_receipts).
    """
    import json as _json
    import shlex
    import subprocess
    import time as _time

    try:
        from control.vram import unload_ollama as _unload
        _unload()
    except Exception:
        pass

    cmd_text = (command or claimed.command or "").strip()

    def rejected(reason: str, *, exit_code=None,
                 duration_ms=None,
                 code: str = "tool_error") -> VerdictEnvelope:
        return VerdictEnvelope(
            ran=False,
            command=cmd_text or claimed.command,
            exit_code=exit_code,
            duration_ms=duration_ms,
            reasoning=f"Receipt rejected: {reason}",
            uncertainty_flags=["tool_failed"],
            agent_flags=list(claimed.uncertainty_flags),
            failure_code=code if code in FAILURE_CODES else "tool_error",
        )

    if not claimed.ran or claimed.exit_code != 0:
        return claimed
    try:
        parts = shlex.split(cmd_text)
    except ValueError:
        return rejected("unparseable command", code="bad_command")
    if len(parts) < 4 or parts[0] != "python" or parts[2] != "--image":
        return rejected("command not in verifiable form", code="bad_command")
    tool_rel, image_arg = parts[1], parts[3]
    try:
        tool = next(
            t for t in manifest.tools
            if t.status == "ready" and t.command == tool_rel
        )
    except StopIteration:
        return rejected(f"unknown or non-ready tool: {tool_rel}",
                        code="not_in_pool")
    # The referee must count exactly what the sessions were offered: a
    # verdict from a tool the pool excludes (the VLM tiers, support
    # tools) is a hallucinated command, never evidence — otherwise an
    # excluded tool could vote and pull a 5-6 GB model onto the GPU.
    if tool.name not in set(diagnostic_pool(manifest)):
        return rejected(f"tool not in the diagnostic pool: {tool_rel}",
                        code="not_in_pool")
    record_image = str(resolve(str(record.get("image_path"))))
    claimed_image = resolve(image_arg)
    if str(claimed_image) != record_image:
        # Copying a long absolute path by hand sometimes duplicates a
        # directory segment (".../ISIC_2019_Test_Input/ISIC_2019_Test_Input/
        # ISIC_0064950.jpg"). The command re-executed below always uses
        # the record's image, so a path that names the same file, does not
        # exist, and differs only by its directory is a typo, not a claim
        # about another image — rejecting it threw away a real verdict.
        # A different filename, or a path that really exists elsewhere,
        # is still a mismatch.
        if claimed_image.exists() or claimed_image.name != Path(record_image).name:
            return rejected("image path does not match the record",
                            code="image_mismatch")
    cmd = [sys.executable, str(resolve(tool_rel)), "--image", record_image]
    if "--metadata" in parts:
        # Metadata is re-taken from the record, never from agent text:
        # agents routinely emit unquoted/broken JSON here.
        cmd += ["--metadata", _json.dumps(record.get("metadata", {}))]
    execute = runner or subprocess.run
    executed = shlex.join(cmd)
    image_sha = file_sha256(record_image)
    if not image_sha:
        return rejected("image unreadable for receipt",
                        code="unreadable_image")
    # Per-round reuse: the exact executed command + image bytes + entropy
    # gate fully determine the tool's output, and the receipt id is a hash
    # of those same inputs, so a hit is provably the same execution rather
    # than a shortcut. 38% of stored receipt rows were a tool re-run on an
    # image it had already been run on in the same round.
    cache_key = "\0".join((executed, image_sha,
                           os.environ.get(ENTROPY_ENV, "")))
    if cache is not None and cache_key in cache:
        return _materialize_receipt(cache[cache_key], claimed, cmd_text,
                                    cached=True)
    started = _time.perf_counter()
    try:
        proc = execute(
            cmd, capture_output=True, text=True, timeout=timeout,
            cwd=str(ROOT_DIR),
        )
    except Exception as exc:
        code = ("timeout" if "timed out" in str(exc).lower()
                else "exec_failed")
        return rejected(f"re-execution failed: {exc}", code=code)
    duration_ms = max(0, int(round((_time.perf_counter() - started) * 1000)))
    if proc.returncode != 0:
        code, detail = tool_failure_detail(proc.stdout, proc.stderr)
        return rejected(f"re-execution exit {proc.returncode}: {detail}",
                        exit_code=proc.returncode, duration_ms=duration_ms,
                        code=code)
    try:
        actual = parse_tool_json(proc.stdout)
    except (ValueError, TypeError) as exc:
        return rejected(f"invalid tool JSON: {str(exc)[:300]}",
                        exit_code=proc.returncode, duration_ms=duration_ms,
                        code="invalid_json")
    if actual.status != "success":
        message = actual.message or "no message"
        return rejected(f"tool reported: {message}",
                        exit_code=proc.returncode, duration_ms=duration_ms,
                        code=classify_tool_failure(message))
    if (tool.category == "diagnostic"
            and (actual.disease_name is None
                 or actual.confidence_score is None)):
        return rejected(
            "diagnostic success omitted disease_name/confidence_score",
            exit_code=proc.returncode, duration_ms=duration_ms,
        )
    stdout_sha = _text_sha256(proc.stdout or "")
    command_sha = _text_sha256(executed)
    receipt_id = _text_sha256("\0".join((
        tool.name, executed, image_sha, stdout_sha, str(proc.returncode)
    )))
    # Flags come from the TOOL's own JSON (entropy gate, quality gate),
    # never from agent prose.
    tool_flags = [
        f for f in actual.uncertainty_flags
        if f in ("borderline", "no_evidence", "tool_failed", "disagreement")
    ]
    receipt = {
        "tool": tool.name,
        "predicted_class": actual.disease_name,
        "confidence": (None if actual.confidence_score is None
                       else float(actual.confidence_score)),
        "flags": tool_flags,
        "receipt_id": receipt_id,
        "command_sha256": command_sha,
        "image_sha256": image_sha,
        "stdout_sha256": stdout_sha,
        "exit_code": proc.returncode,
        "duration_ms": duration_ms,
    }
    if cache is not None:
        cache[cache_key] = receipt
    return _materialize_receipt(receipt, claimed, cmd_text, cached=False)


def verify_receipts(
    claimed: VerdictEnvelope,
    record: dict,
    manifest,  # control.manifest.Manifest
    timeout: int = 300,
    runner=None,
    cache: dict | None = None,
) -> list[VerdictEnvelope]:
    """Receipt EVERY command a session claims, one envelope per tool.

    A session may run 1..n tools (plan.tmp §2.3). Receipting only the
    first hid the second model's result — including a disagreement — so
    each distinct tool is re-executed and returned as its own row. A tool
    repeated within one session is executed once (duplicates add no
    independent evidence). If every command is rejected, the rejections
    are returned so the round records "no evidence" instead of silence.
    """
    from control.decide import receipt_tool

    out: list[VerdictEnvelope] = []
    seen: set[str] = set()
    for cmd in claimed.command_list():
        verdict = verify_receipt(claimed, record, manifest,
                                 timeout=timeout, command=cmd, runner=runner,
                                 cache=cache)
        tool = receipt_tool(cmd)
        if tool in seen:
            continue
        seen.add(tool)
        out.append(verdict)
    return out or [verify_receipt(claimed, record, manifest,
                                  timeout=timeout, runner=runner,
                                  cache=cache)]


def run_ensemble_verdict(record: dict, timeout: int = 600,
                         ) -> VerdictEnvelope | None:
    """Control-side ensemble vote for careful rounds: runs the high-tier
    tool directly (no LLM) and wraps its JSON as a receipted verdict.
    Returns None when the tool fails — never a guess."""
    import json as _json
    import subprocess as _subprocess

    try:
        from control.vram import unload_ollama as _unload3
        _unload3()
    except Exception:
        pass

    cmd = [sys.executable, str(resolve("tools/ensemble_high.py")),
           "--image", str(resolve(str(record.get("image_path")))),
           "--metadata", _json.dumps(record.get("metadata", {}))]
    try:
        proc = _subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout, cwd=str(ROOT_DIR))
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    try:
        payload = parse_tool_json(proc.stdout)
    except (ValueError, TypeError):
        return None
    if (payload.status != "success" or payload.disease_name is None
            or payload.confidence_score is None):
        return None
    try:
        return VerdictEnvelope(
            ran=True,
            command=" ".join(cmd),
            exit_code=0,
            predicted_class=payload.disease_name,
            confidence=float(payload.confidence_score),
            reasoning="control-side ensemble vote (careful route)",
            uncertainty_flags=[
                f for f in payload.uncertainty_flags
                if f in ("borderline", "no_evidence", "tool_failed",
                         "disagreement")],
        )
    except Exception:
        return None


def run_round(
    record_index: int,
    prompt_file: str = "prompt.yaml",
    tool_helper_file: str = "tools/manifest.yaml",
    agent_id: str = "main",
    borderline_threshold: float | None = None,
    careful: bool = False,
    on_stage=None,
    receipt_runner=None,
    strict_models: bool = False,
) -> Path:
    """Run one screening round. `on_stage` (optional) receives
    (stage, payload) progress events — quality/brain/session/critic/
    specialists/referee — for live UI avatars. It must never raise: any
    error inside is swallowed so reporting can never break a round."""
    artifact_check = enforce_manifest(ROOT_DIR, strict_models=strict_models)
    startup_path_check()
    # Physician customization (Phase 8): the doctor's validated thresholds
    # drive the decision — never a hardcoded constant. Invalid doctor files
    # fail the round fast instead of running with silent defaults.
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    thresholds = effective_thresholds("orchestrator")
    # A physician's entropy_threshold edit must reach the model gates, not
    # just the report text. Every tool subprocess inherits this variable.
    os.environ[ENTROPY_ENV] = str(thresholds["entropy_threshold"])
    if borderline_threshold is None:
        borderline_threshold = thresholds["borderline_threshold"]
    if careful:
        # "Be more careful" is a concrete route, not effort: one step
        # tighter within doctor bounds, logged in the audit.
        borderline_threshold = min(borderline_threshold + 0.05, 0.9)
    prompt_path = resolve(prompt_file)
    record = load_record(prompt_path, record_index)
    manifest = load_manifest(resolve(tool_helper_file))
    # plan.tmp §4: diagnostic sessions (§2.3) and specialists (§2.5) always
    # see the same FULL diagnostic pool (VLM excluded). Support tools
    # (quality_gate/preprocess/abcde) are skills ONLY for the Quality
    # Agent (§2.1) and are hidden here.
    pool_names = diagnostic_pool(manifest)
    # The pre-rendered EXACT lines are built AFTER the Quality step, so a
    # cleaned-image hand-off (§2.1) is reflected in every line.

    import time as _time
    timings: dict[str, float] = {}
    _round_t0 = _time.perf_counter()
    run_id = new_run_id()

    def _emit(stage: str, payload: dict | None = None) -> None:
        if on_stage is None:
            return
        try:
            on_stage(stage, {"record_index": record_index,
                             **(payload or {})})
        except Exception:
            pass  # progress reporting must never break a round

    def _observe(stage: str, status: str = "ok", **fields) -> None:
        try:
            append_event(
                event(run_id, stage, status=status,
                      record_index=record_index, **fields),
                root=ROOT_DIR,
            )
        except Exception:
            pass  # observability must never break a round

    _observe("artifacts", checked=artifact_check["checked"],
             warnings=len(artifact_check["warnings"]),
             strict_models=strict_models)

    # plan.tmp chain step 1 (T2): Quality Agent (LLM thinker) decides
    # pass|cleaned|flagged itself; it never aborts the round. The
    # deterministic control-side gate runs FIRST so its numbers can be
    # handed to the agent as read-only evidence (single-writer: control
    # produces the numbers, the model only judges) and then feed the
    # critic flags + audit below. Neither piece decides anything by itself.
    _t0 = _time.perf_counter()
    guard = run_guard(str(record.get("image_path")))
    timings["guard_s"] = round(_time.perf_counter() - _t0, 2)
    _observe("guard", duration_s=timings["guard_s"],
             passed=guard["passed"], flags=len(guard.get("flags", [])))
    _t0 = _time.perf_counter()
    # Same pre-rendered EXACT lines the diagnostic sessions get: the real
    # case image (and preprocess's --output) already filled in, so the
    # Quality Agent has no path to construct itself.
    quality = run_quality(
        record, render_subset_for_case(manifest, QUALITY_TOOLKIT, record),
        agent_id=agent_id, gate_evidence=guard)
    # Control owns the verdict: the gate measured this image, and a
    # text-only role cannot invent a defect on a passing gate. The agent's
    # own call is kept in the record (agent_verdict/agent_reasons).
    quality = bind_quality_to_gate(quality, guard)
    timings["quality_s"] = round(_time.perf_counter() - _t0, 2)
    _emit("quality", {"verdict": quality.get("verdict"),
                      "agent_verdict": quality.get("agent_verdict"),
                      "reasons": quality.get("reasons", [])})
    _observe("quality", duration_s=timings["quality_s"],
             verdict=quality.get("verdict"),
             cleaned=bool(quality.get("cleaned_image")))
    _t0 = _time.perf_counter()
    abcde = run_abcde(str(record.get("image_path")))
    timings["abcde_s"] = round(_time.perf_counter() - _t0, 2)
    _observe("abcde", duration_s=timings["abcde_s"],
             risk_band=abcde.get("risk_band", ""))
    route_info = {"path": "full",
                  "reasons": ["deterministic routing retired (T1); "
                              "full path always"],
                  "retired": True}
    # plan.tmp chain step 2 (T3) + §2.3 thinkers (T4): Brain-loop over
    # FULL-pool thinkers. Each session is a full thinker: case + Quality
    # text + Brain's SHORT steer + FULL diagnostic pool, free choice of
    # 1..n tools in any order. Isolated per session, then destroyed; it
    # never sees other sessions directly, only via the steer note. Code
    # executes Brain orders verbatim, strictly sequentially for GPU. No
    # `for i in range(3)` — the loop advances only on Brain orders, with
    # MAX_SESSIONS as a fail-safe cap, and stops early on Brain `stop`.
    quality_text = quality_line(quality)
    # plan.tmp §2.1: if the Quality Agent actually cleaned the image and
    # the path exists, downstream sessions run on the cleaned copy;
    # otherwise they keep the original. verify_receipt re-executes against
    # the SAME active image, so single-writer numbers stay consistent.
    # The cleaned path is validated against the path this round actually
    # offered (`cleaned_output_path`): a model-authored path is not
    # evidence and could point the round at any file on the machine.
    expected_clean = cleaned_output_path(record)
    cleaned_image = resolve_cleaned_image(record, quality,
                                          expected=expected_clean)
    if quality.get("verdict") == "cleaned" and cleaned_image is None:
        quality["cleaned_rejected"] = (
            "cleaned_image is not the offered output path or is missing: "
            f"{expected_clean}")
    # P0: a failed gate with no agent-cleaned image is exactly the state
    # the sweep left every blurry case in (11/16 flagged, zero preprocess
    # records), so control runs the same preprocess line the skill offers
    # and accepts it only when the gate passes on the cleaned copy. The
    # agent's verdict stands; this adds evidence, not a decision.
    preprocess_info: dict = {}
    if cleaned_image is not None:
        preprocess_info = {"applied": True, "source": "quality agent",
                           "cleaned_image": str(cleaned_image),
                           "accepted": True, "error": ""}
    elif not guard.get("passed", True):
        _t0 = _time.perf_counter()
        cleaned_image, preprocess_info = control_side_clean(record, guard)
        timings["preprocess_s"] = round(_time.perf_counter() - _t0, 2)
        quality["control_preprocess"] = preprocess_info
        _emit("preprocess", {"accepted": preprocess_info.get("accepted"),
                             "error": preprocess_info.get("error", "")})
        _observe("preprocess", duration_s=timings["preprocess_s"],
                 accepted=bool(preprocess_info.get("accepted")))
        if preprocess_info.get("accepted"):
            quality_text += (
                " | control fallback: preprocessing applied to the active "
                "image and the gate passes on the cleaned copy (the "
                "quality verdict itself stands)")
        else:
            quality_text += (
                " | control fallback: preprocess ran but the cleaned copy "
                "still fails the gate, so the original image is in use — "
                "treat quality as the binding limitation"
                + (f" ({preprocess_info.get('error')})"
                   if preprocess_info.get("error") else ""))
    active_record = dict(record)
    active_gate = guard
    if cleaned_image is not None:
        active_record["image_path"] = str(cleaned_image)
        # Re-gate the file the receipts will actually be executed against:
        # preprocess can leave a blurry original blurry, and the decision
        # must bind to the image in use, not to the original.
        active_gate = (preprocess_info.get("gate_after")
                       or run_guard(str(cleaned_image)))
        quality["control_cites"] = [
            *quality.get("control_cites", []),
            gate_cite(active_gate, label="active"),
        ]
    # Pre-rendered EXACT lines for the ACTIVE image (real path + metadata
    # already filled in): sessions copy-paste them, so command-form
    # transcription errors cannot happen.
    def diag_manifest_text() -> str:
        """Toolkit lines + what this round has already receipted.

        Rebuilt per session so the digest reflects the receipts earned so
        far; the command lines themselves never change (same active image
        and metadata), so a reused receipt is provably the same execution.
        """
        return render_subset_for_case(
            manifest, tuple(pool_names), active_record,
            already=session_context_note(verdicts))
    # Reproducibility: hash the exact bytes the receipts were executed
    # against, plus the backend that produced the LLM voices. Without this
    # two runs of the same case are indistinguishable after the fact.
    # Support evidence the sessions cannot otherwise reach: MedSAM
    # boundary metrics on the ACTIVE image. Control runs it once; a
    # failure is recorded as unavailable, never as a missing section.
    _t0 = _time.perf_counter()
    segmentation = run_segmentation(
        str(active_record.get("image_path")))
    timings["segmentation_s"] = round(_time.perf_counter() - _t0, 2)
    _observe("segmentation", duration_s=timings["segmentation_s"],
             available=bool(segmentation.get("available")),
             flags=len(segmentation.get("flags") or []))
    # Machine-measured evidence about the ACTIVE image, handed to every
    # session. It used to be computed and then hidden from the only roles
    # that cannot see the image (ABCDE reached the critic only).
    case_evidence = (
        "abcde risk_band=" + str(abcde.get("risk_band") or "unknown")
        + ", abcde_score=" + str(abcde.get("score"))
        + quality_evidence(active_gate)
        + "; " + format_segmentation_line(segmentation)
    )
    provenance = {
        "image_sha256": file_sha256(active_record.get("image_path")),
        "original_image_sha256": file_sha256(record.get("image_path")),
        "backend": f"openclaw agent={agent_id}",
        "started_at": started_at,
        "run_id": run_id,
    }
    verdicts: list = []
    # Per-round receipt cache (keyed by exact executed command + image
    # bytes + entropy gate) so a repeated tool is served from control's
    # own execution instead of loading the same weights again.
    receipt_cache: dict = {}
    steers: list[dict] = []
    sessions_log: list[dict] = []
    budget_state: list[dict] = []
    stop_reason_text = ""
    brain_history: list[dict] = []
    llm_sessions = 0
    brain_sessions = 0
    _t0 = _time.perf_counter()
    order = run_brain_step(record, quality_text, brain_history, pool_names,
                           agent_id=agent_id)
    brain_sessions += 1
    while True:
        session_no = len(sessions_log) + 1
        steers.append({"session": session_no, **order})
        _emit("brain", {"session": session_no,
                        "stop": bool(order.get("stop")),
                        "steer": order.get("steer", ""),
                        "suggested_subset": order.get(
                            "suggested_subset", []),
                        "why": order.get("why", "")})
        _observe("brain", session=session_no,
                 stop=bool(order.get("stop")),
                 suggested=len(order.get("suggested_subset", [])))
        _session_t0 = _time.perf_counter()
        verified_list = run_session(
            dict(active_record), diag_manifest_text(),
            lambda c: verify_receipts(c, active_record, manifest,
                                     runner=receipt_runner,
                                     cache=receipt_cache),
            agent_id=agent_id, quality_text=quality_text,
            steer=order["steer"], hint=order["suggested_subset"],
            case_evidence=case_evidence)
        session_s = round(_time.perf_counter() - _session_t0, 3)
        llm_sessions += 1
        verdicts.extend(verified_list)
        # One row per tool receipted; the session's headline verdict is the
        # most confident one (display only — every row still votes).
        primary = max(verified_list, key=lambda v: v.confidence or 0.0)
        tools_text = "+".join(dict.fromkeys(
            session_tools(v.command) for v in verified_list))
        _emit("session", {"n": session_no,
                          "steer": order.get("steer", ""),
                          "class": primary.predicted_class,
                          "confidence": primary.confidence,
                          "tools_run": tools_text})
        _observe("session", duration_s=session_s, n=session_no,
                 tools=len(verified_list),
                 receipts=sum(1 for v in verified_list if v.receipt_id),
                 class_name=primary.predicted_class,
                 confidence=primary.confidence)
        brain_history.append(receipt_summary(
            verified_list, session_no, tools=tools_text))
        sessions_log.append({
            "n": session_no,
            "steer": order["steer"],
            "why": order["why"],
            "suggested_subset": order["suggested_subset"],
            "tools_run": tools_text,
            "command": primary.command,
            "commands": [v.command for v in verified_list],
            "class": primary.predicted_class,
            "confidence": primary.confidence,
            "reliability": reliability_of(primary.reasoning),
            "reasoning": primary.reasoning,
            "per_tool": [
                {"tool": v.tool or session_tools(v.command),
                 "class": v.predicted_class,
                 "confidence": v.confidence,
                 "reliability": reliability_of(v.reasoning),
                 "receipt_id": v.receipt_id,
                 "exit_code": v.exit_code,
                 "duration_ms": v.duration_ms,
                 "failure_code": v.failure_code,
                 "cached": v.cached,
                 "command_sha256": v.command_sha256,
                 "image_sha256": v.image_sha256,
                 "stdout_sha256": v.stdout_sha256}
                for v in verified_list
            ],
        })
        budget_state.append({
            "n": session_no,
            "tools": list(dict.fromkeys(
                session_tools(v.command) for v in verified_list)),
            "winner": leader_class(verdicts),
        })
        if len(sessions_log) >= MAX_SESSIONS:
            stop_reason_text = f"hard cap (MAX_SESSIONS={MAX_SESSIONS})"
            break
        # P2b: a session that added no new tool and did not move the
        # leading class is the point of diminishing returns; the sweep ran
        # six cases to the cap on repeats alone.
        budget_reason = session_budget_stop(budget_state)
        if budget_reason:
            stop_reason_text = budget_reason
            _observe("budget_stop", session=session_no, reason=budget_reason)
            steers.append({"session": session_no, "stop": True, "steer": "",
                           "why": budget_reason, "suggested_subset": [],
                           "stopped": True})
            break
        order = run_brain_step(record, quality_text, brain_history,
                               pool_names, agent_id=agent_id)
        brain_sessions += 1
        if order.get("stop"):
            # Session numbering counts SESSIONS, not receipts: a session
            # with two tools used to inflate the stop note's number.
            stop_reason_text = "brain stop"
            steers.append({"session": len(sessions_log) + 1, **order,
                           "stopped": True})
            break
    timings["workers_s"] = round(_time.perf_counter() - _t0, 2)

    _t0 = _time.perf_counter()
    if careful:
        extra = run_ensemble_verdict(active_record)
        if extra is not None:
            verdicts.append(extra)
    timings["careful_ensemble_s"] = round(_time.perf_counter() - _t0, 2)

    # Critic runs EXACTLY ONCE per round, post-loop only (plan.tmp T6):
    # one advisory session that can only sustain an objection with cites,
    # never confirm/clear/diagnose. Never per-session (judging incomplete
    # evidence causes false objections). Toolkit: read-only receipts +
    # Quality flags. Invalid output = silence (changes nothing); a
    # sustained objection forces suspicious-refer in decide().
    critic_sustained, critic_reasons = False, []
    _t0 = _time.perf_counter()
    critic_sustained, critic_reasons = run_critic(
        verdicts,
        list(guard.get("flags", []))
        + ([f"abcde:{abcde['risk_band']}"] if abcde.get("risk_band")
           else []),
        agent_id=agent_id,
        quality_text=quality_text,
    )
    timings["critic_s"] = round(_time.perf_counter() - _t0, 2)
    _emit("critic", {"sustained": critic_sustained,
                     "reasons": critic_reasons})
    _observe("critic", duration_s=timings["critic_s"],
             sustained=critic_sustained, reasons=len(critic_reasons))

    # Specialists run on disagreement only (plan.tmp T7): the trigger is
    # code counting (≥2 distinct countable classes, top-2 by re-executed
    # confidence) — counting, not diagnosis, so it stays in code. Each
    # advocate gets a DIFFERENT Brain-written angle for its disease (same
    # FULL pool + envelope schema + receipt verification as every worker).
    # A Brain failure falls back to the static template (audit-logged);
    # the advocate sessions still run.
    _t0 = _time.perf_counter()
    diseases = shortlist(verdicts) or []
    _emit("specialists", {"triggered": bool(diseases),
                          "shortlist": diseases})
    briefs, brief_source = ({}, "none")
    if diseases:
        briefs, brief_source = run_specialist_briefs(
            diseases, brain_history, quality_text, agent_id=agent_id)
    specialist_verdicts = []
    specialist_sessions = 0
    for disease in diseases:
        record_with_role = dict(active_record)
        record_with_role["role_extra"] = advocate_brief(
            disease, diseases, briefs[disease])
        specialist_sessions += 1
        confined = [
            confine_specialist(v, disease, diseases)
            for v in run_session(
                record_with_role, diag_manifest_text(),
                lambda c: verify_receipts(c, active_record, manifest,
                                     runner=receipt_runner,
                                     cache=receipt_cache),
                agent_id=agent_id, quality_text=quality_text,
                case_evidence=case_evidence)
        ]
        specialist_verdicts.extend(confined)
        _emit("specialist", {"disease": disease,
                             "class": ", ".join(
                                 str(v.predicted_class) for v in confined),
                             "countable": any(v.is_countable()
                                              for v in confined)})
    timings["specialists_s"] = round(_time.perf_counter() - _t0, 2)
    _observe("specialists", duration_s=timings["specialists_s"],
             triggered=bool(diseases), shortlist=len(diseases))
    verdicts.extend(specialist_verdicts)

    # P1b: the vote is weighted by each tool's calibrated accuracy, so a
    # 0.65-accuracy model cannot outvote a 0.84 one on the same question.
    tool_vote_weights = vote_weights()
    decision = decide(verdicts, borderline_threshold=borderline_threshold,
                      confidence_threshold=thresholds["confidence_threshold"],
                      critic_objection=critic_sustained,
                      quality_flagged=quality_binds(quality, active_gate),
                      tool_weights=tool_vote_weights)
    # Persistent specialist disagreement is named, never averaged away:
    # two confident advocates for different diseases must refer.
    spec_classes = sorted({
        v.predicted_class for v in specialist_verdicts if v.is_countable()
    })
    if len(spec_classes) > 1:
        decision = {
            "decision": "suspicious",
            "reason": (f"specialist dilemma: {spec_classes[0]} vs "
                       f"{spec_classes[1]}"),
            "rule": RULE_DILEMMA,
            "verdicts_counted": sum(1 for v in verdicts if v.is_countable()),
        }
    _emit("referee", {"decision": decision["decision"],
                       "reason": decision["reason"],
                       "rule": decision.get("rule", "unknown"),
                       "likely_class": decision.get("likely_class"),
                       "likely_confidence": decision.get("likely_confidence")})
    _observe("referee", decision=decision["decision"],
             rule=decision.get("rule", "unknown"),
             counted=decision.get("verdicts_counted", 0))
    specialist_texts = [
        {"disease": v.predicted_class, "reasoning": v.reasoning}
        for v in specialist_verdicts if v.is_countable()
    ]
    # The backend name is known only after the sessions have run, so fill
    # it in from the model/provider the agent calls actually reported.
    provenance["backend"] = last_backend(agent_id)
    # Report the thresholds the decision ACTUALLY used (the careful route
    # tightens borderline_threshold; printing the un-bumped dict would
    # misstate the rule behind the verdict).
    report_thresholds = {**thresholds,
                         "borderline_threshold": borderline_threshold}
    report = build_report(
        record, verdicts, decision, thresholds=report_thresholds,
        quality=quality, steers=steers, sessions=sessions_log,
        critic={"sustained": critic_sustained,
                "reasons": critic_reasons},
        specialist_texts=specialist_texts, provenance=provenance,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out = ROOT_DIR / "report" / f"round_{record_index}_{stamp}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    append_audit({
        "event": "round",
        "run_id": run_id,
        "record_index": record_index,
        "image": record.get("image_path"),
        "provenance": provenance,
        "careful": careful,
        "route": route_info,
        "quality": quality,
        "quality_text": quality_text,
        "cleaned_image": (str(cleaned_image) if cleaned_image else None),
        "steers": steers,
        "sessions": sessions_log,
        "receipts": [receipt_ledger_row(v) for v in verdicts
                     if v.receipt_id],
        "tool_failures": [
            {"tool": v.tool or session_tools(v.command),
             "code": v.failure_code,
             "message": (v.reasoning or "").removeprefix(
                 "Receipt rejected: ")[:300]}
            for v in verdicts if v.failure_code
        ],
        "llm_sessions": (llm_sessions + 1 + brain_sessions + 1
                         + specialist_sessions),
        "timings": timings,
        "guard": {"passed": guard["passed"], "flags": guard["flags"]},
        "abcde": {"risk_band": abcde["risk_band"],
                  "score": abcde["score"]},
        "segmentation": {
            "available": bool(segmentation.get("available")),
            "iou": segmentation.get("iou"),
            "metrics": segmentation.get("metrics") or {},
            "flags": segmentation.get("flags") or [],
            "mask_path": segmentation.get("mask_path") or "",
            "error": segmentation.get("error") or "",
        },
        "preprocess": preprocess_info or {},
        "critic": {"sustained": critic_sustained,
                   "reasons": critic_reasons},
        # P3: specialist rows appear in Part A, so the audit carries them
        # too. Without this a report row (including a confined vote) had
        # no machine record behind it — the gap the receipt-code failure
        # exposed in the 16-case sweep.
        "specialists": {"shortlist": diseases,
                         "brief_source": brief_source,
                         "briefs": briefs,
                         "counted": spec_classes,
                         "verdicts": [receipt_ledger_row(v)
                                      for v in specialist_verdicts]},
        "decision": decision["decision"],
        "reason": decision["reason"],
        "class_candidates": decision.get("class_candidates"),
        "class_ambiguous": decision.get("class_ambiguous"),
        "report": out.name,
        "thresholds": thresholds,
        # Vote weights are part of the decision record: without them a
        # replayed round cannot reproduce its own verdict.
        "tool_weights": tool_vote_weights,
        "triage": decision.get("triage"),
        "stop_reason": stop_reason_text or "brain stop or single session",
    })
    _observe("round_end", duration_s=round(_time.perf_counter() - _round_t0, 3),
             decision=decision["decision"], rule=decision.get("rule"),
             receipts=sum(1 for v in verdicts if v.receipt_id),
             report=out.name)
    ping(f"Round {record_index} complete: {decision['decision']} ({out.name})",
         level="info")
    return out


def ping(message: str, level: str = "info") -> None:
    """Best-effort desktop toast (Phase 6 notify hook). A missing desktop
    or failing hook must never break a round: all errors swallowed."""
    import subprocess

    try:
        subprocess.run(
            [sys.executable, str(ROOT_DIR / "tools" / "notify.py"),
             "--message", message, "--level", level],
            capture_output=True, timeout=30, cwd=str(ROOT_DIR),
        )
    except Exception:  # noqa: BLE001 - notification is informational only
        pass
