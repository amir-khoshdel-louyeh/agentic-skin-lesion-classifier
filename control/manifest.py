"""Manifest v2 loader and validator (proposal.tmp Section 5).

Each tool declares: name, command (repo-relative), category, requires,
produces, modality, calibrated, vram_budget_gb, tier. Future categories
(e.g. preprocessing) plug in with zero code changes.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError


class ToolEntry(BaseModel, frozen=True):
    name: str = Field(min_length=1)
    command: str = Field(min_length=1)
    # Repo-relative weight paths this tool loads. Declared rather than
    # discovered so `control.toolstatus` can answer "is this tool usable?"
    # without importing torch or guessing at model-directory names.
    weights: list[str] = Field(default_factory=list)
    category: str = Field(min_length=1)
    requires: list[str] = Field(default_factory=list)
    produces: list[str] = Field(default_factory=list)
    modality: str = Field(min_length=1)
    calibrated: bool = False
    vram_budget_gb: float = Field(default=2.0, ge=0)
    tier: str = ""
    status: str = "ready"


class Manifest(BaseModel, frozen=True):
    version: int = Field(default=2, ge=2)
    tools: list[ToolEntry]

    def by_name(self, name: str) -> ToolEntry:
        for tool in self.tools:
            if tool.name == name:
                return tool
        raise KeyError(f"Unknown tool: {name}")

    def by_category(self, category: str) -> list[ToolEntry]:
        return [t for t in self.tools if t.category == category]

    def capable_of(self, need: str, have: list[str]) -> list[ToolEntry]:
        """Tools producing `need` whose requirements are subset of `have`."""
        return [
            t for t in self.tools
            if need in t.produces and set(t.requires) <= set(have)
        ]


def load_manifest(path: Path) -> Manifest:
    payload: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return Manifest(**payload)
    except ValidationError as exc:
        raise ValueError(f"Invalid manifest {path}: {exc}") from exc


USAGE_BY_CATEGORY = {
    # Non-image categories need their real CLI shape; the generic
    # `--image` form would mislead agents (Phase 6 reporting tools).
    "preprocessing": "--image <path> --output <path> [--steps hair,denoise]",
    "reporting": "--input <markdown> --output <pdf>",
    "notification": "--message <text> [--level info|warning|error]",
}


COMMAND_FORM_RULE = (
    "Every command MUST start with the word `python` — copy a line "
    "below EXACTLY, replacing only the <path> argument. A skill name "
    "is NOT a command."
)

# Scratch directory for the Quality Agent's preprocess output. Lives under
# report/ (git-ignored runtime artifacts) and resolves relative to ROOT_DIR
# in control.quality.resolve_cleaned_image.
CLEANED_DIR = "report/cleaned"

ROOT_DIR = Path(__file__).resolve().parent.parent


def absolute_path(value: str | Path | None) -> str:
    """Absolute, resolved path for anything handed to an agent.

    Agent sessions execute in the OpenClaw workspace, not in this repo
    (`cwd=/home/<user>/.openclaw/workspace`), so a relative path in a
    pre-rendered line can resolve to a different tree than the referee's
    re-execution. Absolute paths make the session and the receipt agree
    by construction.
    """
    path = Path(str(value or "")).expanduser()
    if not path.is_absolute():
        path = ROOT_DIR / path
    return str(path.resolve())


def cleaned_output_path(record: dict) -> str:
    """Stable scratch path for a case's cleaned image (absolute)."""
    stem = Path(str(record.get("image_path") or "")).stem
    return absolute_path(f"{CLEANED_DIR}/{stem or 'case'}_cleaned.jpg")


def render_subset_for_case(manifest: Manifest, names: tuple[str, ...],
                           record: dict, already: str = "") -> str:
    """Pre-rendered EXACT command lines for one case.

    Every line is complete and runnable as written: the real image path
    and (where required) the real metadata JSON are already filled in.
    Sessions choose 1..n LINES freely but run them EXACTLY (copy-paste):
    nothing left to retype, rename, or misquote. Unknown names raise
    KeyError (fail fast).

    Non-`--image` arguments are filled too (preprocess needs `--output`),
    so a role never has to construct a path itself — the Quality Agent's
    hand-built paths were the source of its observed path failures.
    """
    import json as _json

    wanted = set(names)
    known = {t.name for t in manifest.tools}
    unknown = wanted - known
    if unknown:
        raise KeyError(f"Unknown tools in subset: {sorted(unknown)}")
    image = absolute_path(record.get("image_path"))
    metadata = _json.dumps(record.get("metadata", {}), ensure_ascii=False)
    lines = ["Choose 1..n of these EXACT lines and run each EXACTLY as",
             "written (copy-paste the whole line).",
             COMMAND_FORM_RULE, ""]
    if already:
        lines += [already, ""]
    for tool in manifest.tools:
        if tool.status != "ready" or tool.name not in wanted:
            continue
        cmd = f"python {tool.command} --image {image}"
        if "metadata" in tool.requires:
            cmd += f" --metadata '{metadata}'"
        if tool.category == "preprocessing":
            cmd += f" --output {cleaned_output_path(record)}"
        # Label each line with the module stem, NOT the dashed manifest
        # name: sessions copied `skin-lesion-high` (the old label) into
        # `command`, which the referee rejected as a non-command. The
        # label now matches the filename the command must name.
        label = Path(tool.command).stem
        lines.append(f"- {label}: `{cmd}`")
    return "\n".join(lines)


def render_subset(manifest: Manifest, names: tuple[str, ...]) -> str:
    """Prompt-safe listing restricted to `names` (per-role toolkit).

    Plan.tmp §4: sessions see only their installed skills. Ready tools
    not in `names` are hidden. Unknown names raise KeyError so a
    renamed manifest entry fails fast instead of silently narrowing
    the toolkit.
    """
    wanted = set(names)
    known = {t.name for t in manifest.tools}
    unknown = wanted - known
    if unknown:
        raise KeyError(f"Unknown tools in subset: {sorted(unknown)}")
    lines = ["Available tools (use EXACTLY these commands):",
             COMMAND_FORM_RULE, ""]
    for tool in manifest.tools:
        if tool.status != "ready" or tool.name not in wanted:
            continue
        usage = USAGE_BY_CATEGORY.get(
            tool.category, "--image <path> [--metadata <json>]")
        lines.append(
            f"- {tool.name} [{tool.tier}]: "
            f"`python {tool.command} {usage}` "
            f"(needs: {', '.join(tool.requires) or 'nothing'})"
        )
    return "\n".join(lines)
