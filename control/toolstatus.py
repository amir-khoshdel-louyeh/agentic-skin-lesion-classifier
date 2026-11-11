"""Control-side availability view of the tool pool.

Filesystem-only: no GPU, no model load, no subprocess. Cheap enough to
rebuild before every Brain step, and the same implementation backs
`tools/tool_status.py`, so what the CLI reports and what the Brain is
told cannot drift apart.

Why it exists: sessions used to choose tools blind. A tool whose weights
are absent, whose calibration record failed the gate, or that is blocked
from the pool was indistinguishable from a healthy one until the
re-execution came back empty, and the reason then never left the referee.
"""

from __future__ import annotations

from pathlib import Path

from control.calibration import blocked_tools, load_registry
from control.manifest import load_manifest

ROOT_DIR = Path(__file__).resolve().parent.parent


def _weights_state(tool, root: Path) -> tuple[bool, list[str]]:
    """(all present, missing repo-relative paths) for one tool's weights."""
    missing: list[str] = []
    for relative in tool.weights:
        path = root / relative
        if not path.exists():
            missing.append(relative)
        elif path.is_dir() and not any(p.is_file() for p in path.rglob("*")):
            missing.append(relative)
    return not missing, missing


def tool_status(manifest=None, root: Path = ROOT_DIR,
                pool_names=None) -> dict:
    """Per-tool readiness: weights, calibration gate, availability.

    `available` is the conjunction a session can rely on: the tool is
    ready in the manifest, its declared weight paths exist, its
    calibration record (when it has one) cleared the gate, and it is not
    blocked from the diagnostic pool.
    """
    root = Path(root)
    manifest = manifest or load_manifest(root / "tools" / "manifest.yaml")
    registry = load_registry(root)
    blocked = blocked_tools(root)
    wanted = set(pool_names) if pool_names is not None else None
    rows: list[dict] = []
    for tool in manifest.tools:
        if wanted is not None and tool.name not in wanted:
            continue
        weights_ok, missing = _weights_state(tool, root)
        record = registry.get(tool.name)
        if record is not None:
            gate = ("pass" if (record.get("gate") or {}).get("passed")
                    else "fail")
        elif tool.calibrated:
            gate = "no_record"
        else:
            gate = "not_required"
        rows.append({
            "name": tool.name,
            "category": tool.category,
            "tier": tool.tier,
            "requires": list(tool.requires),
            "vram_gb": tool.vram_budget_gb,
            "weights_present": weights_ok,
            "missing_weights": missing,
            "calibration_gate": gate,
            "available": bool(
                weights_ok
                and gate not in ("fail", "no_record")
                and tool.status == "ready"
                and tool.name not in blocked
            ),
        })
    available = sum(1 for row in rows if row["available"])
    return {
        "status": "success",
        "tool": "tool-status",
        "root": str(root),
        "summary": {
            "tools": len(rows),
            "available": available,
            "unavailable": len(rows) - available,
        },
        "tools": rows,
    }


def availability_line(pool_names, manifest=None,
                      root: Path = ROOT_DIR) -> str:
    """One-line availability digest for the Brain prompt.

    Names only the unusable tools, so a healthy pool costs one short line
    instead of eleven. Never raises: a broken status check must not stop a
    round, and the Brain's existing receipt digest still shows this
    round's failures.
    """
    try:
        report = tool_status(manifest=manifest, root=root,
                             pool_names=pool_names)
    except Exception:  # noqa: BLE001 - advisory context only
        return ""
    rows = report["tools"]
    if not rows:
        return ""
    unusable = [row for row in rows if not row["available"]]
    if not unusable:
        return (f"{len(rows)}/{len(rows)} pool tools available "
                "(weights present, calibration gate passed).")
    details = []
    for row in unusable:
        reason = (f"weights missing: {', '.join(row['missing_weights'])}"
                  if row["missing_weights"]
                  else f"calibration {row['calibration_gate']}")
        details.append(f"{row['name']} ({reason})")
    return (f"{report['summary']['available']}/{len(rows)} pool tools "
            "available; unusable: " + "; ".join(details))
