"""Entry point for the Agentic Skin Lesion Classifier (see proposal.tmp).

Thin CLI dispatcher over the orchestrator logic in orchestrator.run_round:
  python main.py --record-index 0    # single round
  python main.py --no-interactive    # all records, sequential
  python main.py --chat --record 3   # grounded physician Q&A on record 3
  python main.py --doctor-check      # validate prompts/*.doctor.md

The retired prompt-only pipeline is gone (plan.tmp §6): every mode below
runs the chain (Quality → Brain-loop → Critic → Specialists → Referee)
or the grounded post-lock sidecar — never a single mega-prompt.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from skin_agent import load_prompt_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Agentic Skin Lesion Classifier — orchestrator entry point."
    )
    parser.add_argument(
        "--prompt-file",
        default=str(ROOT_DIR / "prompt.yaml"),
        help="Path to the prompt records file (relative or absolute).",
    )
    parser.add_argument(
        "--record-index",
        type=int,
        default=None,
        help="Zero-based record index for single-round mode.",
    )
    parser.add_argument(
        "--record",
        type=int,
        default=None,
        help="Zero-based record index for chat mode.",
    )
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Batch mode: process records sequentially without chat.",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Physician Q&A mode on the selected record (grounded).",
    )
    parser.add_argument(
        "--doctor-check",
        action="store_true",
        help="Validate prompts/*.doctor.md (bounds 0.6-0.9, "
        "only-more-cautious, no safety overrides) and print the "
        "effective thresholds. Exits non-zero on any violation.",
    )
    parser.add_argument(
        "--agent-id",
        default="main",
        help="OpenClaw agent ID (default: main).",
    )
    parser.add_argument(
        "--tool-helper-file",
        default=str(ROOT_DIR / "tools" / "manifest.yaml"),
        help="Tool manifest path (relative or absolute).",
    )
    parser.add_argument(
        "--ask",
        action="store_true",
        help="Answer one grounded question on a completed round.",
    )
    parser.add_argument(
        "--question",
        default=None,
        help="Question text for --ask (answered from stored evidence).",
    )
    parser.add_argument(
        "--redo",
        action="store_true",
        help="Re-run a completed round and report decision changes.",
    )
    parser.add_argument(
        "--careful",
        action="store_true",
        help="Re-run a round on the careful route (tighter threshold "
        "plus control-side ensemble vote).",
    )
    parser.add_argument(
        "--strict-models",
        action="store_true",
        help="Fail the round if a manifest-listed model artefact is "
        "missing; calibration integrity is always enforced.",
    )
    parser.add_argument(
        "--agent-model",
        default=None,
        help="Per-run OpenClaw model override (e.g. ollama/qwen3:8b).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the desktop GUI instead of the CLI.",
    )
    return parser


def resolve(path_str: str) -> Path:
    """Cross-platform path standard: normalize everything to absolute Paths."""
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path


def run_cli(args) -> None:
    if args.agent_model:
        os.environ["SKIN_AGENT_MODEL"] = args.agent_model
    if args.doctor_check:
        from control.prompts import doctor_check

        report = doctor_check()
        failed = False
        for role, info in report.items():
            status = "OK" if info["ok"] else "FAILED"
            print(f"[{role}] {status}")
            for name, value in info["effective"].items():
                print(f"  {name}: {value}")
            for err in info["errors"]:
                print(f"  ! {err}")
            failed = failed or not info["ok"]
        raise SystemExit(1 if failed else 0)
    if args.ask:
        if not args.question:
            raise SystemExit("--ask requires --question <text>.")
        from control.doctor_qa import answer as doctor_answer

        payload = doctor_answer(args.question, record_index=args.record,
                                agent_id=args.agent_id)
        print(payload["answer"])
        if payload.get("cites"):
            print("\nSources: " + "; ".join(payload["cites"]))
        return
    if args.redo or args.careful:
        if args.record is None:
            raise SystemExit("--redo/--careful require --record <index>.")
        from control.controller import careful, load_case, redo

        try:
            state = load_case(args.record)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        if args.careful:
            fresh = careful(state, agent_id=args.agent_id)
            print(f"Careful round report: {fresh.report_name} "
                  f"({fresh.decision})")
        else:
            fresh, changed = redo(state, agent_id=args.agent_id)
            print(f"Round report: {fresh.report_name} ({fresh.decision})"
                  + (" — DECISION CHANGED" if changed else " — unchanged"))
        return
    prompt_path = resolve(args.prompt_file)
    tool_helper_path = resolve(args.tool_helper_file)

    if args.chat:
        if args.record is None:
            raise SystemExit("--chat requires --record <index>.")
        from control.controller import run_grounded_chat

        try:
            run_grounded_chat(args.record, agent_id=args.agent_id)
        except FileNotFoundError as exc:
            raise SystemExit(
                f"{exc}\nHint: run the round first "
                f"(--record-index {args.record})."
            ) from exc
        return

    if args.no_interactive or args.record_index is not None:
        from orchestrator import run_round

        if args.no_interactive and args.record_index is None:
            from control.decide import append_audit

            records = load_prompt_records(prompt_path)
            for index in range(len(records)):
                try:
                    out = run_round(
                        index,
                        prompt_file=str(prompt_path),
                        tool_helper_file=str(tool_helper_path),
                        agent_id=args.agent_id,
                        strict_models=args.strict_models,
                    )
                    print(f"Round {index} report: {out}")
                except Exception as exc:
                    # One bad record must not kill the sweep.
                    append_audit({
                        "event": "round_failed",
                        "record_index": index,
                        "error": str(exc)[:500],
                    })
                    print(f"Round {index} FAILED ({exc}); continuing.")
                    from orchestrator import ping

                    ping(f"Round {index} FAILED: {str(exc)[:200]}",
                         level="error")
            return
        out = run_round(
            args.record_index or 0,
            prompt_file=str(prompt_path),
            tool_helper_file=str(tool_helper_path),
            agent_id=args.agent_id,
            strict_models=args.strict_models,
        )
        print(f"Round report: {out}")
        return

    # No mode selected: show usage instead of silently running the old
    # prompt-only path (which no longer exists).
    build_parser().print_help()


def _run_gui() -> None:
    from gui import main as gui_main

    gui_main()


def _interactive_cli() -> None:
    import subprocess

    agent_id = "main"
    agent_model = os.environ.get("SKIN_AGENT_MODEL")
    prompt_path = resolve("prompt.yaml")
    tool_helper_path = resolve("tools/manifest.yaml")

    def _run_one(index: int, careful: bool = False) -> None:
        from orchestrator import run_round

        out = run_round(
            index,
            prompt_file=str(prompt_path),
            tool_helper_file=str(tool_helper_path),
            agent_id=agent_id,
            strict_models=False,
            careful=careful,
        )
        print(f"Round report: {out}")

    while True:
        print()
        print("CLI mode")
        print("  1. Run one case")
        print("  2. Run all cases")
        print("  3. Grounded chat (physician Q&A)")
        print("  4. Redo a round")
        print("  5. Careful run")
        print("  6. Doctor check")
        print("  7. Test System (ISIC2019 end-to-end)")
        print("  8. Launch GUI")
        print("  0. Exit")
        choice = input("Choose [0-8]: ").strip()
        try:
            if choice == "0":
                return
            if choice == "1":
                index = int(input("Record index: ").strip())
                _run_one(index, careful=False)
            elif choice == "2":
                from control.decide import append_audit
                from skin_agent import load_prompt_records

                from skin_agent import load_prompt_records
                from orchestrator import run_round

                records = load_prompt_records(prompt_path)
                for index in range(len(records)):
                    try:
                        out = run_round(
                            index,
                            prompt_file=str(prompt_path),
                            tool_helper_file=str(tool_helper_path),
                            agent_id=agent_id,
                            strict_models=False,
                        )
                        print(f"Round {index} report: {out}")
                    except Exception as exc:
                        append_audit({
                            "event": "round_failed",
                            "record_index": index,
                            "error": str(exc)[:500],
                        })
                        print(f"Round {index} FAILED ({exc}); continuing.")
            elif choice == "3":
                record = int(input("Record index: ").strip())
                question = input("Question: ").strip()
                from control.doctor_qa import answer as doctor_answer

                payload = doctor_answer(
                    question, record_index=record, agent_id=agent_id)
                print(payload["answer"])
                if payload.get("cites"):
                    print("\nSources: " + "; ".join(payload["cites"]))
            elif choice == "4":
                record = int(input("Record index: ").strip())
                from control.controller import load_case, redo

                state = load_case(record)
                fresh, changed = redo(state, agent_id=agent_id)
                print(f"Round report: {fresh.report_name} ({fresh.decision})"
                      + (" — DECISION CHANGED" if changed else " — unchanged"))
            elif choice == "5":
                record = int(input("Record index: ").strip())
                from control.controller import careful, load_case

                state = load_case(record)
                fresh = careful(state, agent_id=agent_id)
                print(f"Careful round report: {fresh.report_name} "
                      f"({fresh.decision})")
            elif choice == "6":
                from control.prompts import doctor_check

                report = doctor_check()
                for role, info in report.items():
                    status = "OK" if info["ok"] else "FAILED"
                    print(f"[{role}] {status}")
                    for name, value in info["effective"].items():
                        print(f"  {name}: {value}")
                    for err in info["errors"]:
                        print(f"  ! {err}")
            elif choice == "7":
                subprocess.run(
                    [sys.executable,
                     str(ROOT_DIR / "tools" / "run_isic2019_e2e.py")],
                    cwd=str(ROOT_DIR),
                )
            elif choice == "8":
                _run_gui()
            else:
                print("Invalid choice.")
        except (ValueError, FileNotFoundError, Exception) as exc:
            print(f"Error: {exc}")


def main() -> None:
    if len(sys.argv) == 1 and sys.stdin.isatty():
        print("Choose interface: [c] CLI  [g] GUI")
        while True:
            choice = input("Mode [c/g]: ").strip().lower()
            if choice in {"c", "cli"}:
                _interactive_cli()
                return
            if choice in {"g", "gui"}:
                _run_gui()
                return
            print("Please enter c or g.")
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "gui", False):
        _run_gui()
        return
    run_cli(args)


if __name__ == "__main__":
    main()
