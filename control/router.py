"""Tool wrappers for Quality Agent (plan.tmp T1 — decision logic RETIRED).

`route()` decision logic is DELETED per plan.tmp §6/T1: no deterministic
code may decide quality/route/tool/stop. What remains here are plain
tool callers (ABCDE, preprocess probe, lesion segmentation) that return
evidence, never a path or a decision. Segmentation is support evidence:
a mask and its boundary metrics are handed to the sessions as text, and
the tool never casts a diagnostic vote.
"""

from __future__ import annotations

import subprocess
import sys

from control.paths import ROOT_DIR, resolve
from control.tooljson import parse_tool_json


def run_abcde(image: str) -> dict:
    """Return {risk_band, score, flags, error}. Never raises."""
    try:
        from control.vram import unload_ollama as _unload
        _unload()  # sequential GPU: LLM out before any tool loads
    except Exception:
        pass
    cmd = [sys.executable, str(resolve("tools/abcde_analyzer.py")),
           "--image", str(resolve(image))]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=180, cwd=str(ROOT_DIR))
    except Exception as exc:  # noqa: BLE001 - evidence, not crash
        return {"risk_band": "", "score": None, "flags": ["tool_failed"],
                "error": str(exc)[:200]}
    if proc.returncode != 0:
        return {"risk_band": "", "score": None, "flags": ["tool_failed"],
                "error": proc.stderr.strip()[-200:]}
    try:
        payload = parse_tool_json(proc.stdout)
    except (ValueError, TypeError) as exc:
        return {"risk_band": "", "score": None, "flags": ["tool_failed"],
                "error": f"invalid tool JSON: {str(exc)[:200]}"}
    if payload.status != "success":
        return {"risk_band": "", "score": None, "flags": ["tool_failed"],
                "error": str(payload.message)[:200]}
    if not payload.risk_band:
        return {"risk_band": "", "score": None, "flags": ["tool_failed"],
                "error": "ABCDE tool omitted risk_band"}
    return {"risk_band": payload.risk_band.lower(),
            "score": payload.abcde_score,
            "flags": list(payload.uncertainty_flags),
            "error": ""}


SEGMENTATION_FLAGS = (
    "mask_empty", "lesion_too_small", "lesion_too_large",
    "touches_border", "irregular_border", "low_mask_confidence",
)


def _no_segmentation(error: str) -> dict:
    return {"available": False, "iou": None, "metrics": {},
            "flags": ["tool_failed"], "mask_path": "", "error": error}


def run_segmentation(image: str, timeout: int = 300, runner=None) -> dict:
    """MedSAM boundary evidence for one image. Never raises, never votes.

    Returns {available, iou, metrics, flags, mask_path, error}. A missing
    checkpoint, VRAM guard or crash becomes available=False carrying the
    tool's own message, so a round records no-evidence for this resource
    instead of failing or silently omitting it.
    """
    try:
        from control.vram import unload_ollama as _unload
        _unload()  # sequential GPU: LLM out before a 3 GB model loads
    except Exception:
        pass
    from control.tooljson import tool_failure_detail

    cmd = [sys.executable, str(resolve("tools/lesion_segmentation.py")),
           "--image", str(resolve(image))]
    execute = runner or subprocess.run
    try:
        proc = execute(cmd, capture_output=True, text=True,
                       timeout=timeout, cwd=str(ROOT_DIR))
    except Exception as exc:  # noqa: BLE001 - evidence, not crash
        return _no_segmentation(str(exc)[:200])
    if proc.returncode != 0:
        _code, message = tool_failure_detail(proc.stdout, proc.stderr)
        return _no_segmentation(message[:200])
    try:
        payload = parse_tool_json(proc.stdout)
    except (ValueError, TypeError) as exc:
        return _no_segmentation(f"invalid tool JSON: {str(exc)[:200]}")
    if payload.status != "success":
        return _no_segmentation(str(payload.message)[:200])
    return {
        "available": True,
        "iou": payload.mask_iou_score,
        "metrics": dict(payload.metrics or {}),
        "flags": [f for f in payload.uncertainty_flags
                  if f in SEGMENTATION_FLAGS],
        "mask_path": payload.mask_path or "",
        "error": "",
    }


def format_segmentation_line(evidence: dict) -> str:
    """Compact, prompt-safe one-line rendering of the segmentation result."""
    if not evidence.get("available"):
        return ("segmentation: unavailable ("
                + (evidence.get("error") or "no evidence") + ")")
    metrics = evidence.get("metrics") or {}
    parts = [f"iou={evidence.get('iou')}"]
    for key in ("area_fraction", "compactness", "solidity",
                "border_index", "bbox_x1"):
        value = metrics.get(key)
        if value is not None:
            parts.append(f"{key}={value}")
    parts.append("touches_border="
                 + str(bool(metrics.get("touches_border"))).lower())
    parts.append("flags=" + (",".join(evidence.get("flags") or [])
                             or "none"))
    return "segmentation: " + ", ".join(parts)


def probe_preprocess(image: str, timeout: int = 300) -> dict:
    """Run preprocess to a temp file and report deltas. Never raises.

    Returns {hair_pixels, improved, error}: `improved` is True when the
    cleaned copy passes quality while the original did not.

    Retained on purpose (plan.tmp T1): the orchestrator does not call
    this — the Quality Agent runs `preprocess` through its own skill —
    but it stays as a plain, control-side evidence probe (tests /
    maintenance). It reports deltas only and never returns a route or
    decision, so it cannot become a decider.
    """
    import tempfile
    from pathlib import Path as _Path

    try:
        from control.vram import unload_ollama as _unload2
        _unload2()  # sequential GPU: LLM out before any tool loads
    except Exception:
        pass
    try:
        with tempfile.TemporaryDirectory(prefix="preprobe_") as tmp:
            out = str(_Path(tmp) / "cleaned.jpg")
            cmd = [sys.executable, str(resolve("tools/preprocess.py")),
                   "--image", str(resolve(image)),
                   "--output", out, "--steps", "hair,denoise"]
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=timeout, cwd=str(ROOT_DIR))
            if proc.returncode != 0:
                return {"hair_pixels": 0, "improved": False,
                        "error": proc.stderr.strip()[-200:] or "exit!=0"}
            try:
                payload = parse_tool_json(proc.stdout)
            except (ValueError, TypeError) as exc:
                return {"hair_pixels": 0, "improved": False,
                        "error": f"invalid tool JSON: {str(exc)[:200]}"}
            if payload.status != "success":
                return {"hair_pixels": 0, "improved": False,
                        "error": str(payload.message)[:200]}
            if (payload.quality_pass_before is None
                    or payload.quality_pass_after is None
                    or payload.hair_pixels_inpainted is None):
                return {"hair_pixels": 0, "improved": False,
                        "error": "preprocess omitted quality/result fields"}
            return {"hair_pixels": payload.hair_pixels_inpainted,
                    "improved": (payload.quality_pass_before is False
                                 and payload.quality_pass_after is True),
                    "error": ""}
    except Exception as exc:  # noqa: BLE001 - evidence, not crash
        return {"hair_pixels": 0, "improved": False,
                "error": str(exc)[:200]}
