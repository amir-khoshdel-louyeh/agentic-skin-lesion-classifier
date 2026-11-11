"""Tool availability checks: the pool is inspectable without a GPU."""

from pathlib import Path

from control.brain import build_brain_prompt, diagnostic_pool
from control.manifest import Manifest, ToolEntry, load_manifest
from control.toolstatus import availability_line, tool_status

ROOT = Path(__file__).resolve().parent.parent


def _manifest():
    return load_manifest(ROOT / "tools" / "manifest.yaml")


def test_status_covers_every_manifest_tool():
    manifest = _manifest()
    report = tool_status(manifest=manifest)

    assert report["status"] == "success"
    assert {row["name"] for row in report["tools"]} == {
        tool.name for tool in manifest.tools
    }
    for row in report["tools"]:
        assert isinstance(row["weights_present"], bool)
        assert row["calibration_gate"] in (
            "pass", "fail", "no_record", "not_required"
        )
        assert isinstance(row["available"], bool)
    assert report["summary"]["tools"] == len(report["tools"])


def test_pool_only_filters_to_the_diagnostic_pool():
    manifest = _manifest()
    pool = diagnostic_pool(manifest)
    report = tool_status(manifest=manifest, pool_names=pool)

    assert {row["name"] for row in report["tools"]} == set(pool)


def test_missing_weights_make_a_tool_unavailable(tmp_path):
    entry = ToolEntry(
        name="ghost-tool",
        command="tools/ghost_tool.py",
        weights=["models/does-not-exist"],
        category="diagnostic",
        requires=["image"],
        modality="image",
        tier="test",
    )
    report = tool_status(manifest=Manifest(tools=[entry]), root=tmp_path)

    row = report["tools"][0]
    assert row["weights_present"] is False
    assert row["available"] is False
    assert "models/does-not-exist" in row["missing_weights"]


def test_availability_line_names_unusable_tools(tmp_path):
    entry = ToolEntry(
        name="ghost-tool",
        command="tools/ghost_tool.py",
        weights=["models/does-not-exist"],
        category="diagnostic",
        requires=["image"],
        modality="image",
        tier="test",
    )
    line = availability_line(["ghost-tool"],
                             manifest=Manifest(tools=[entry]), root=tmp_path)

    assert "0/1 pool tools available" in line
    assert "ghost-tool" in line
    assert "models/does-not-exist" in line


def test_brain_prompt_carries_availability():
    prompt = build_brain_prompt(
        {"image_path": "case.jpg", "metadata": {}},
        "Quality: pass",
        [],
        "role text",
        ["ham10000-cnn"],
        availability="11/11 pool tools available",
    )

    assert "Tool availability (control-side, read-only):" in prompt
    assert "11/11 pool tools available" in prompt
