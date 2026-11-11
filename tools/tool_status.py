"""Read-only tool availability report (no GPU, no weights loaded).

Prints the JSON contract the rest of the tool layer uses: per tool, whether
its declared weight paths exist, its calibration gate, its requirements and
VRAM budget, and whether it is currently usable. Backed by
`control/toolstatus.py`, the same code the Brain is shown, so a manual
check and the prompt cannot disagree.

    python tools/tool_status.py                 # every manifest tool
    python tools/tool_status.py --pool-only     # diagnostic pool only
    python tools/tool_status.py --json          # explicit (default) JSON
"""

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.toolstatus import tool_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Report tool availability without loading any model.")
    parser.add_argument("--pool-only", action="store_true",
                        help="report only the calibration-gated pool")
    parser.add_argument("--json", action="store_true",
                        help="JSON output (always on; kept for symmetry)")
    args = parser.parse_args()

    names = None
    if args.pool_only:
        from control.brain import diagnostic_pool
        from control.manifest import load_manifest

        manifest = load_manifest(BASE_DIR / "tools" / "manifest.yaml")
        names = diagnostic_pool(manifest)
    payload = tool_status(pool_names=names)
    if names is not None:
        payload["pool_only"] = True
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
