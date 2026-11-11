"""Strict parser for JSON emitted by local tools.

Python's default decoder accepts duplicate keys (last value wins) and
non-finite numbers (NaN/Infinity). Both are unsafe at a trust boundary:
a second value can silently replace evidence, and NaN bypasses ordinary
range comparisons. Tool output is therefore parsed with duplicate keys
and non-finite constants rejected before the strict Pydantic model.
"""

from __future__ import annotations

import json

from control.schemas import ToolResult

MAX_TOOL_JSON_CHARS = 1_000_000


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    payload: dict = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"duplicate JSON key: {key}")
        payload[key] = value
    return payload


def _reject_constant(value: str):
    raise ValueError(f"non-finite JSON number: {value}")


def classify_tool_failure(message: str) -> str:
    """Map a tool's own error text to a stable reason code.

    Codes exist so a rejected tool is actionable: a VRAM guard failure is
    transient (unload, retry) while missing weights are not.
    """
    text = (message or "").lower()
    if "vram guard" in text or "out of memory" in text or "cuda oom" in text:
        return "vram"
    if "weights missing" in text:
        return "weights_missing"
    if "timed out" in text or "timeout" in text:
        return "timeout"
    if "image not found" in text:
        return "image_missing"
    return "tool_error"


def tool_failure_detail(stdout: str, stderr: str) -> tuple[str, str]:
    """(code, message) from a failed tool run.

    Tools report failures as `{"status": "error", "message": ...}` on
    STDOUT with exit 1 (`tools/isic_common.py:fail`). Reading only stderr
    discards exactly the actionable sentence.
    """
    import json

    message = ""
    try:
        payload = json.loads(stdout or "")
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        raw = payload.get("message")
        if isinstance(raw, str) and raw.strip():
            message = raw.strip()
    if not message and stderr and stderr.strip():
        message = stderr.strip()[-300:]
    message = message[:300] or "no tool output"
    return classify_tool_failure(message), message


def parse_tool_json(raw: str) -> ToolResult:
    """Parse and validate a tool payload without permissive coercion."""
    if not isinstance(raw, str):
        raise ValueError("tool output is not text")
    if len(raw) > MAX_TOOL_JSON_CHARS:
        raise ValueError(
            f"tool JSON exceeds {MAX_TOOL_JSON_CHARS} characters"
        )
    payload = json.loads(
        raw,
        object_pairs_hook=_no_duplicate_keys,
        parse_constant=_reject_constant,
    )
    if not isinstance(payload, dict):
        raise ValueError("tool output is not a JSON object")
    return ToolResult.model_validate(payload)
