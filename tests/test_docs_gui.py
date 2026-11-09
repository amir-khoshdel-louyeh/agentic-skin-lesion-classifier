"""Docs + GUI wiring checks (plan.tmp T12, stdlib only).
Run: .venv/bin/python -m pytest tests/test_docs_gui.py

Locks in: README describes the chain (not guard→router→screen/full),
role-skill installs, and the two-part report; the cases-only GUI has one
Main tab that runs the chain (Start + avatars + stage log) and answers
post-lock questions through the §2.7 grounding (ask/load_case) only; the
four prompt roles stay registered; the retired prompt-only pipeline is
gone from main.py/skin_agent.py; plan TODOs all checked.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

def test_docs_gui_checks():
    failures = []


    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name
              + (f" — {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)


    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    gui = (ROOT / "gui.py").read_text(encoding="utf-8")

    # 1. README: chain, not the retired pipeline.
    check("readme-chain", "Brain-loop" in readme or "BRAIN-LOOP" in readme
          or "Brain loop" in readme)
    check("readme-no-screen-path", "screen (clear cases, NO LLM)" not in readme)
    roles = ("quality", "brain", "diagnostic", "critic", "specialist", "chat")
    check("readme-role-skills",
          ("./openclaw-skills/quality" in readme
           or "./openclaw-skills/$skill" in readme)
          and all(role in readme for role in roles), str(roles))
    check("readme-no-tier-install",
          "skills/skin-lesion-fast" not in readme)
    check("readme-two-part", "Part A" in readme and "Part B" in readme)

    # 2. GUI is cases + one Main tab: Start button, avatars, no
    # chat/doctor/tools machinery.
    check("gui-main-tab", "Notebook" in gui and "_build_main_tab" in gui
          and '"  Main  "' in gui)
    check("gui-case-card", "_case_card" in gui and "_refresh_cases" in gui
          and "_on_case" in gui)
    check("gui-maximized", 'state("zoomed")' in gui)
    check("gui-start", "Start" in gui and "_on_start" in gui
          and "run_round" in gui and "on_stage" in gui)
    check("gui-avatars", "Canvas" in gui and "_draw_chain" in gui
          and "_activate" in gui and "_apply_stage" in gui)
    check("gui-avatar-stages", all(s in gui for s in
          ("quality", "brain", "critic", "referee", "GREEN_AVATAR")))
    check("gui-run-stem", "_run_stem" in gui
          and "currently selected one" in gui)
    check("gui-chat-box", "_build_chat_box" in gui and "chat_box" in gui
          and "chat_entry" in gui and "_chat_line" in gui)
    check("gui-stage-log", "_log_stage" in gui and "[Referee]" in gui
          and "[Session" in gui)
    check("gui-ask-stop", "_on_ask" in gui and "_ask_worker" in gui
          and "_on_stop" in gui and "chat_done" in gui)
    check("gui-no-chat-tab", "_send_chat" not in gui
          and "Physician chat" not in gui)
    check("gui-no-doctor", "doctor_role" not in gui and "PROMPT_ROLES" not in gui)
    check("gui-report-status", "latest_report" in gui)

    # 2b. Case intake: any local image + metadata, persisted for rounds.
    check("gui-custom-image", "askopenfilename" in gui
          and "_on_pick_image" in gui and "IMAGE_SUFFIXES" in gui)
    check("gui-custom-metadata", all(name in gui for name in
          ("patient_var", "age_var", "sex_var", "site_var")))
    check("gui-custom-add", "_on_add_case" in gui
          and "_on_remove_case" in gui and "gui_custom_cases.json" in gui)
    check("gui-combined-prompt", "write_combined_prompt" in gui
          and "gui_cases.yaml" in gui)

    # 2c. Doctor metrics: every role's three thresholds, validated on save.
    check("gui-metrics-tab", "_build_metrics_tab" in gui
          and '"  Doctor metrics  "' in gui)
    check("gui-metrics-keys", all(key in gui for key in
          ("borderline_threshold", "confidence_threshold",
           "entropy_threshold")))
    check("gui-metrics-validate", "validate_thresholds" in gui
          and "_on_save_metrics" in gui and "rewrite_role_thresholds" in gui)
    check("gui-metrics-reset", "_on_reset_metrics" in gui
          and "DEFAULTS" in gui and "_on_check_metrics" in gui)
    check("gui-metrics-readonly-calibration", "hash-checked" in gui
          and "read-only" in gui)

    # 3. run_round emits stage progress for avatars (default off).
    orch_text = (ROOT / "orchestrator.py").read_text(encoding="utf-8")
    import inspect  # noqa: E402
    import orchestrator  # noqa: E402

    sig = inspect.signature(orchestrator.run_round)
    check("on-stage-param", "on_stage" in sig.parameters
          and sig.parameters["on_stage"].default is None)
    for stage in ("quality", "brain", "session", "critic", "specialists",
                  "specialist", "referee"):
        check(f"emit-{stage}", f'_emit("{stage}"' in orch_text)
    check("emit-steers", orch_text.count(
        '"steer": order.get("steer", "")') >= 2)

    # 3. Prompt roles registry intact (GUI no longer consumes it).
    from control.prompts import ROLES  # noqa: E402

    check("four-roles", set(ROLES) == {"orchestrator", "agent", "quality",
                                       "brain"})

    # 5. GUI compiles (headless-safe check: no display needed).
    import py_compile  # noqa: E402

    try:
        py_compile.compile(str(ROOT / "gui.py"), doraise=True)
        check("gui-compiles", True)
    except py_compile.PyCompileError as exc:
        check("gui-compiles", False, str(exc)[:200])

    # 5b. The retired prompt-only pipeline is gone: main.py dispatches to
    # the chain + grounded sidecar only, and skin_agent.py is transport.
    main_text = (ROOT / "main.py").read_text(encoding="utf-8")
    check("main-no-legacy", "run_interactive_chat" not in main_text
          and "send_records_to_openclaw" not in main_text)
    check("main-grounds-chat", "run_grounded_chat" in main_text)
    skin_text = (ROOT / "skin_agent.py").read_text(encoding="utf-8")
    check("skin-agent-no-megaprompt", "DEFAULT_OPENCLAW_PROMPT" not in skin_text
          and "send_records_to_openclaw" not in skin_text
          and "run_openclaw_cli" in skin_text)

    # 6. Plan TODOs all checked when the local design note is present.
    plan_path = ROOT / "plan.tmp"
    if plan_path.exists():
        plan = plan_path.read_text(encoding="utf-8")
        check("plan-all-done", "- [ ] T" not in plan
              and sum(1 for line in plan.splitlines()
                      if line.startswith("- [x] T")) == 12)
    else:
        print("SKIP plan-all-done — plan.tmp is not checked in")

    assert not failures, f"{len(failures)} failures: {failures}"
