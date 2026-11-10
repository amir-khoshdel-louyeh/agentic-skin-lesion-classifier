"""Tkinter desktop app for the Agentic Skin Lesion Classifier.

Two working surfaces:

* **Main** — pick one of the 24 demo cases or add any local image with its
  metadata, then run the full chain (Quality → Brain loop → Critic →
  Specialists → Referee) and ask grounded questions about the completed
  round. Reports land in `report/`.
* **Doctor metrics** — the physician-editable thresholds in
  `prompts/*.doctor.md` (`borderline_threshold`, `confidence_threshold`,
  `entropy_threshold`) for every role. Values are validated with the same
  rules the CLI uses: bounds [0.60, 0.90] and only-more-cautious edits
  from the factory defaults. Model calibration files are hash-locked by
  `artifacts/manifest.json` and stay read-only here.

Usage: .venv/bin/python gui.py
"""

import json
import queue
import re
import subprocess
import sys
import tempfile
import threading
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import yaml
from PIL import Image

from control.chat import latest_report
from control.eval import DX_TO_CLASS
from control.prompts import (DEFAULTS, ROLES, THRESHOLD_MAX, THRESHOLD_MIN,
                             doctor_check, parse_thresholds,
                             validate_thresholds)

PROMPT_FILE = ROOT_DIR / "prompt.yaml"
# Runtime artefacts (report/ is git-ignored): custom cases entered in the
# GUI and the combined prompt file the round loader reads.
CUSTOM_CASES_FILE = ROOT_DIR / "report" / "gui_custom_cases.json"
COMBINED_PROMPT_FILE = ROOT_DIR / "report" / "gui_cases.yaml"
PROMPTS_DIR = ROOT_DIR / "prompts"
THUMB_SIZE = (300, 300)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
                  ".webp"}

METRIC_KEYS = ("borderline_threshold", "confidence_threshold",
               "entropy_threshold")
METRIC_HELP = {
    "borderline_threshold":
        "Borderline floor: any verdict below it (or flagged borderline) "
        "forces 'suspicious'. Higher = more referrals.",
    "confidence_threshold":
        "Minimum confidence a benign conclusion may rest on. Higher = "
        "more referrals.",
    "entropy_threshold":
        "Entropy gate inside the tools; a distribution above it is "
        "flagged borderline. Lower = more referrals.",
}

# ----- palette -----
BG = "#f2f4f8"
CARD = "#ffffff"
TEXT = "#111928"
MUTED = "#6b7280"
GREEN = "#057a55"
GREEN_BG = "#def7ec"
GRAY_AVATAR = "#c3c9d4"
GREEN_AVATAR = "#12a56b"
AMBER_BG = "#fdf6b2"
AMBER = "#8e4b10"
TITLE_FONT = ("TkDefaultFont", 13, "bold")
HEAD_FONT = ("TkDefaultFont", 16, "bold")

# Chain stages in order: avatar key → label.
STAGES = (
    ("quality", "Quality"),
    ("brain", "Brain"),
    ("critic", "Critic"),
    ("spec", "Specialists"),
    ("referee", "Referee"),
)

_THRESHOLD_LINE = re.compile(
    r"^(borderline_threshold|confidence_threshold|entropy_threshold)"
    r"\s*:\s*[0-9]*\.?[0-9]+\s*$",
    re.MULTILINE,
)


def load_records() -> list[dict]:
    test_dir = ROOT_DIR / "dataset" / "ISIC2019_challenge_test" / "ISIC_2019_Test_Input"
    if test_dir.is_dir():
        ground_truth = ROOT_DIR / "dataset" / "ISIC2019_challenge_test" / "ISIC_2019_Test_GroundTruth.csv"
        labels: dict[str, str] = {}
        if ground_truth.is_file():
            import csv as _csv
            from control.eval import DX_TO_CLASS as _DX
            code_to_name = _DX
            with ground_truth.open(encoding="utf-8", newline="") as handle:
                for row in _csv.DictReader(handle):
                    stem = (row.get("image") or "").strip()
                    if not stem:
                        continue
                    def _is_one(value):
                        try:
                            return float(value or 0) == 1.0
                        except ValueError:
                            return False
                    positives = [
                        name for code, name in code_to_name.items()
                        if _is_one(row.get(code))
                    ]
                    is_unk = _is_one(row.get("UNK"))
                    if len(positives) == 1 and not is_unk:
                        labels[stem] = positives[0]
                    elif not positives and is_unk:
                        labels[stem] = "UNK"
        records = []
        for path in sorted(test_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                metadata = {}
                if path.stem in labels:
                    metadata["ground_truth"] = labels[path.stem]
                records.append({
                    "image_path": str(path.relative_to(ROOT_DIR)),
                    "metadata": metadata,
                })
        if records:
            return records
    records = yaml.safe_load(PROMPT_FILE.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("prompt.yaml must hold a list of records.")
    return [{"image_path": rec.get("image_path", ""),
             "metadata": dict(rec.get("metadata") or {})}
            for rec in records if isinstance(rec, dict)]


def load_custom_cases() -> list[dict]:
    """Custom cases entered in the GUI (empty when the file is absent)."""
    path = CUSTOM_CASES_FILE
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(payload, list):
        return []
    out = []
    for rec in payload:
        if isinstance(rec, dict) and isinstance(rec.get("image_path"), str):
            out.append({"image_path": rec["image_path"],
                        "metadata": dict(rec.get("metadata") or {})})
    return out


def write_custom_cases(cases: list[dict]) -> None:
    CUSTOM_CASES_FILE.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_CASES_FILE.write_text(
        json.dumps(cases, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")


def write_combined_prompt(records: list[dict]) -> Path:
    """One prompt file with the demo records plus the GUI's custom cases.

    Rounds are indexed, so custom cases get indices after the demo set.
    Keeping a single merged file gives every case a stable index that
    `run_round`, `latest_report` and the grounded Q&A all understand.
    """
    payload = [{"image_path": rec["image_path"],
                "metadata": dict(rec.get("metadata") or {})}
               for rec in records]
    COMBINED_PROMPT_FILE.parent.mkdir(parents=True, exist_ok=True)
    COMBINED_PROMPT_FILE.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8")
    return COMBINED_PROMPT_FILE


def doctor_text(role: str) -> str:
    return (PROMPTS_DIR / f"{role}.doctor.md").read_text(encoding="utf-8")


def effective_for_role(role: str) -> dict[str, float]:
    """Factory defaults overridden by whatever the doctor file sets."""
    return {**DEFAULTS, **parse_thresholds(doctor_text(role))}


def rewrite_role_thresholds(role: str, values: dict[str, float]) -> str:
    """Doctor text with the three threshold lines set to `values`.

    Comments and free-text guidance are preserved; a missing line is
    appended. The caller validates the result before writing.
    """
    text = doctor_text(role)

    def replace(match: re.Match) -> str:
        key = match.group(1)
        return f"{key}: {values[key]:.2f}"

    updated = _THRESHOLD_LINE.sub(replace, text)
    present = {m.group(1) for m in _THRESHOLD_LINE.finditer(updated)}
    missing = [key for key in METRIC_KEYS if key not in present]
    if missing:
        if not updated.endswith("\n"):
            updated += "\n"
        updated += "\n" + "\n".join(
            f"{key}: {values[key]:.2f}" for key in missing) + "\n"
    return updated


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Skin Lesion Classifier — Cases & Doctor metrics")
        self.minsize(980, 640)
        try:
            self.attributes("-zoomed", True)
        except tk.TclError:
            try:
                self.state("zoomed")
            except tk.TclError:
                self.geometry(
                    f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}+0+0")
        self.configure(bg=BG)
        self._style()
        try:
            self.project_records = load_records()
            self.custom_records = load_custom_cases()
        except Exception as exc:  # noqa: BLE001 - show and exit cleanly
            messagebox.showerror("Startup failed", str(exc))
            raise SystemExit(1)
        self.dataset_dir = ROOT_DIR
        if self.project_records:
            first = Path(self.project_records[0]["image_path"])
            self.dataset_dir = (first.parent if first.is_absolute()
                                else (ROOT_DIR / first).parent)
        self.prompt_path = write_combined_prompt(self._combined())
        self._reindex()
        self.photo: tk.PhotoImage | None = None
        self.tmpdir = Path(tempfile.mkdtemp(prefix="skin_gui_"))
        self.preview_file = self.tmpdir / "preview.ppm"
        self.results: queue.Queue = queue.Queue()
        self._run_stem: str = ""
        self._stage_state: dict[str, dict] = {}
        self._metric_vars: dict[tuple[str, str], tk.StringVar] = {}
        self._reset_stages()
        self._build()
        self._load_metrics()
        self._refresh_cases()
        if self.cases.get_children():
            try:
                self.cases.selection_set(str(self.records[0]["_index"]))
                self._on_case()
            except (tk.TclError, IndexError, KeyError):
                pass
        self.after(200, self._poll)

    # ----- records -----
    def _combined(self) -> list[dict]:
        return self.project_records + self.custom_records

    @property
    def records(self) -> list[dict]:
        return self._combined()

    def _reindex(self) -> None:
        for i, rec in enumerate(self.records):
            rec["_index"] = i
            rec["_custom"] = i >= len(self.project_records)

    def _persist_cases(self) -> None:
        write_custom_cases(self.custom_records)
        self.prompt_path = write_combined_prompt(self._combined())
        self._reindex()

    # ----- chrome -----
    def _style(self) -> None:
        style = ttk.Style(self)
        for theme in ("clam", "alt", "default"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure(".", background=BG, foreground=TEXT)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Card.TLabel", background=CARD, foreground=TEXT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED)
        style.configure("CardMuted.TLabel", background=CARD,
                        foreground=MUTED)
        style.configure("Warn.TLabel", background=BG, foreground=AMBER)

    def _build(self) -> None:
        header = ttk.Frame(self)
        header.pack(fill=tk.X, padx=12, pady=(10, 4))
        ttk.Label(header, text="Agentic Skin Lesion Classifier",
                  font=HEAD_FONT).pack(side=tk.LEFT)
        self.case_count_var = tk.StringVar(value=f"{len(self.records)} cases")
        self.dataset_dir_var = tk.StringVar(value=str(self.dataset_dir))
        ttk.Label(header, textvariable=self.case_count_var,
                   style="Muted.TLabel").pack(side=tk.LEFT, pady=6)
        ttk.Label(header, textvariable=self.dataset_dir_var, style="Muted.TLabel",
                   font=("TkDefaultFont", 8)).pack(side=tk.LEFT, padx=12, pady=6)
        ttk.Label(header, text="Research use only",
                   style="Muted.TLabel").pack(side=tk.RIGHT)
        ttk.Button(header, text="Test System",
                   command=self._on_test_system).pack(side=tk.RIGHT, padx=(8, 8))

        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=12)
        paned.add(self._case_card(), weight=1)
        right = ttk.Frame(self)
        paned.add(right, weight=3)
        self._main_paned = paned
        self.after(200, lambda: (print('CALLBACK FIRED', flush=True), self._position_main_paned()))
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill=tk.BOTH, expand=True)
        self._build_main_tab()
        self._build_metrics_tab()

        self.status = ttk.Label(self, text="Select a case",
                                style="Muted.TLabel", anchor=tk.W)
        self.status.pack(fill=tk.X, padx=12, pady=(4, 8))

    # ----- Main tab -----
    def _build_main_tab(self) -> None:
        tab = ttk.Frame(self)
        self.tabs.add(tab, text="  Main  ")
        bar = ttk.Frame(tab)
        bar.pack(fill=tk.X, padx=10, pady=8)
        self.main_case_var = tk.StringVar(value="No case selected")
        ttk.Label(bar, textvariable=self.main_case_var,
                  font=TITLE_FONT).pack(side=tk.LEFT)
        self.start_btn = ttk.Button(bar, text="▶  Start",
                                    command=self._on_start)
        self.start_btn.pack(side=tk.LEFT, padx=12)
        self.careful_btn = ttk.Button(bar, text="Careful run",
                                      command=self._on_careful)
        self.careful_btn.pack(side=tk.LEFT)
        self.redo_btn = ttk.Button(bar, text="Redo",
                                   command=self._on_redo)
        self.redo_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.report_btn = ttk.Button(bar, text="Open report",
                                     command=self._on_open_report)
        self.report_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.main_status_var = tk.StringVar(value="Idle.")
        ttk.Label(bar, textvariable=self.main_status_var,
                  style="Muted.TLabel").pack(side=tk.LEFT, padx=12)
        self.chain = tk.Canvas(tab, bg=CARD, highlightthickness=0,
                                height=120)
        self.chain.pack(fill=tk.X, padx=10, pady=(0, 6))
        self.chain.bind("<Configure>", lambda _e: self._draw_chain())
        self.main_body = ttk.Frame(tab)
        self.main_body.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
        self._build_chat_box()
        self._draw_chain()

    def _build_chat_box(self) -> None:
        box_frame = ttk.Frame(self.main_body)
        box_frame.pack(fill=tk.BOTH, expand=True)
        self.chat_box = tk.Text(box_frame, wrap=tk.WORD, bg=CARD,
                                relief=tk.FLAT, state=tk.DISABLED,
                                padx=8, pady=8, height=14,
                                font=("TkDefaultFont", 9))
        scroll = ttk.Scrollbar(box_frame, command=self.chat_box.yview)
        self.chat_box.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.chat_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        for tag, fg in (("stage", "#1a56db"), ("user", "#111928"),
                        ("assist", "#057a55"), ("sys", "#6b7280"),
                        ("error", "#9b1c1c")):
            self.chat_box.tag_configure(tag, foreground=fg)
        entry_bar = ttk.Frame(self.main_body)
        entry_bar.pack(fill=tk.X, pady=(6, 0))
        self.chat_entry = ttk.Entry(entry_bar)
        self.chat_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.chat_entry.bind("<Return>", lambda _e: self._on_ask())
        ttk.Button(entry_bar, text="Send",
                   command=self._on_ask).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(entry_bar, text="■ Stop",
                   command=self._on_stop).pack(side=tk.LEFT, padx=(8, 0))

    # ----- Doctor metrics tab -----
    def _build_metrics_tab(self) -> None:
        tab = ttk.Frame(self)
        self.tabs.add(tab, text="  Doctor metrics  ")
        pad = {"padx": 10, "pady": 4}
        ttk.Label(tab, text="Decision thresholds (physician-editable)",
                  font=TITLE_FONT).grid(row=0, column=0, sticky=tk.W, **pad)
        ttk.Label(
            tab,
            text=("Bounds 0.60–0.90. Edits may only move toward caution "
                  f"(defaults: borderline {DEFAULTS['borderline_threshold']}, "
                  f"confidence {DEFAULTS['confidence_threshold']}, entropy "
                  f"{DEFAULTS['entropy_threshold']}). Raising a floor or "
                  "lowering entropy means more 'suspicious — refer'."),
            wraplength=760, justify=tk.LEFT,
            style="Muted.TLabel").grid(row=1, column=0, columnspan=4,
                                       sticky=tk.W, **pad)
        head = ttk.Frame(tab)
        head.grid(row=2, column=0, columnspan=4, sticky=tk.EW, **pad)
        for col, text in enumerate(("Role", *METRIC_KEYS, "")):
            ttk.Label(head, text=text,
                      font=("TkDefaultFont", 9, "bold")).grid(
                row=0, column=col, padx=6, pady=2, sticky=tk.W)
        for row, role in enumerate(ROLES, start=3):
            ttk.Label(tab, text=role).grid(row=row, column=0,
                                           sticky=tk.W, **pad)
            for col, key in enumerate(METRIC_KEYS, start=1):
                var = tk.StringVar()
                self._metric_vars[(role, key)] = var
                ttk.Spinbox(tab, from_=THRESHOLD_MIN,
                            to=THRESHOLD_MAX, increment=0.01,
                            textvariable=var, width=7).grid(
                    row=row, column=col, sticky=tk.W, padx=6, pady=2)
            ttk.Button(tab, text="Reset",
                       command=lambda r=role: self._on_reset_metrics(r)
                       ).grid(row=row, column=4, sticky=tk.W, padx=6)
        buttons = ttk.Frame(tab)
        buttons.grid(row=len(ROLES) + 3, column=0, columnspan=5,
                     sticky=tk.W, **pad)
        ttk.Button(buttons, text="Save thresholds",
                   command=self._on_save_metrics).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Reload",
                   command=self._load_metrics).pack(side=tk.LEFT, padx=8)
        ttk.Button(buttons, text="Check all roles",
                   command=self._on_check_metrics).pack(side=tk.LEFT)
        self.metrics_status = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.metrics_status,
                  wraplength=760, justify=tk.LEFT).grid(
            row=len(ROLES) + 4, column=0, columnspan=5, sticky=tk.W, **pad)
        help_text = "\n".join(f"• {METRIC_HELP[key]}" for key in METRIC_KEYS)
        ttk.Label(
            tab,
            text=(help_text + "\n• Model calibration files (temperature, "
                  "melanoma bias) are hash-checked by "
                  "artifacts/manifest.json and stay read-only; refit them "
                  "with tools/fit_temperature.py and regenerate the "
                  "manifest deliberately."),
            wraplength=780, justify=tk.LEFT,
            style="Muted.TLabel").grid(row=len(ROLES) + 5, column=0,
                                       columnspan=5, sticky=tk.W, **pad)

    def _load_metrics(self) -> None:
        for role in ROLES:
            effective = effective_for_role(role)
            for key in METRIC_KEYS:
                self._metric_vars[(role, key)].set(
                    f"{effective[key]:.2f}")
        self.metrics_status.set("Loaded from prompts/*.doctor.md")

    def _on_check_metrics(self) -> None:
        report = doctor_check()
        lines = []
        for role, info in report.items():
            state = "OK" if info["ok"] else "FAILED"
            line = f"{role}: {state}"
            if info["errors"]:
                line += " — " + "; ".join(str(e) for e in info["errors"])
            lines.append(line)
        self.metrics_status.set(" | ".join(lines))

    def _values_for_role(self, role: str) -> dict[str, float]:
        values: dict[str, float] = {}
        for key in METRIC_KEYS:
            raw = self._metric_vars[(role, key)].get().strip()
            try:
                values[key] = float(raw)
            except ValueError as exc:
                raise ValueError(
                    f"{role}.{key}: '{raw}' is not a number") from exc
        return values

    def _on_save_metrics(self) -> None:
        """Validate every role, then write all doctor files or none."""
        pending: list[tuple[str, str, dict[str, float]]] = []
        errors: list[str] = []
        for role in ROLES:
            try:
                values = self._values_for_role(role)
                updated = rewrite_role_thresholds(role, values)
                validate_thresholds(updated, role=role)
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
                continue
            pending.append((role, updated, values))
        if errors:
            message = "\n".join(errors)
            self.metrics_status.set("NOT saved — " + message)
            messagebox.showerror("Threshold check failed", message)
            return
        for role, updated, _values in pending:
            (PROMPTS_DIR / f"{role}.doctor.md").write_text(
                updated, encoding="utf-8")
        summary = ", ".join(
            f"{role}: {values['borderline_threshold']:.2f}/"
            f"{values['confidence_threshold']:.2f}/"
            f"{values['entropy_threshold']:.2f}"
            for role, _text, values in pending)
        self.metrics_status.set(f"Saved — {summary}")
        self._load_metrics()

    def _on_reset_metrics(self, role: str) -> None:
        for key in METRIC_KEYS:
            self._metric_vars[(role, key)].set(f"{DEFAULTS[key]:.2f}")
        try:
            values = self._values_for_role(role)
            updated = rewrite_role_thresholds(role, values)
            validate_thresholds(updated, role=role)
        except (OSError, ValueError) as exc:
            self.metrics_status.set(f"{role}: reset failed — {exc}")
            return
        (PROMPTS_DIR / f"{role}.doctor.md").write_text(updated,
                                                       encoding="utf-8")
        self.metrics_status.set(f"{role}: thresholds reset to defaults")
        self._load_metrics()

    # ----- chat -----
    def _chat_line(self, text: str, tag: str = "sys") -> None:
        self.chat_box.configure(state=tk.NORMAL)
        self.chat_box.insert(tk.END, text + "\n", tag)
        self.chat_box.see(tk.END)
        self.chat_box.configure(state=tk.DISABLED)

    def _log_stage(self, stage: str, payload: dict) -> None:
        # Image stem snapshotted at Start: the user may click other cases
        # mid-round, and the log must name the RUNNING case, not the
        # currently selected one.
        img = self._run_stem or "?"
        if stage == "quality":
            reasons = "; ".join(payload.get("reasons", [])[:2])
            self._chat_line(
                f"[Quality] in: image {img} → out: "
                f"{payload.get('verdict', '?')} ({reasons})", "stage")
        elif stage == "brain":
            self._chat_line(
                f"[Brain steer {payload.get('session', '?')}] in: Quality + "
                f"receipts → out: {payload.get('steer', '')[:160]} "
                f"(why: {payload.get('why', '')[:160]})", "stage")
        elif stage == "session":
            self._chat_line(
                f"[Session {payload.get('n', '?')}] in: steer → out: "
                f"tool={payload.get('tools_run', '?')}, "
                f"class={payload.get('class', '?')}, "
                f"conf={payload.get('confidence', '?')}", "stage")
        elif stage == "critic":
            if payload.get("sustained"):
                reasons = "; ".join(payload.get("reasons", [])[:2])
                self._chat_line(
                    f"[Critic] in: receipts + flags → OBJECTION: {reasons}",
                    "stage")
            else:
                self._chat_line(
                    "[Critic] in: receipts + flags → silence.", "stage")
        elif stage == "specialists":
            if payload.get("triggered"):
                self._chat_line(
                    "[Specialists] trigger: "
                    f"{' vs '.join(payload.get('shortlist', []))}", "stage")
            else:
                self._chat_line(
                    "[Specialists] skipped (no dilemma).", "stage")
        elif stage == "specialist":
            self._chat_line(
                f"[Advocate {payload.get('disease', '?')}] out: "
                f"class={payload.get('class', '?')}", "stage")
        elif stage == "referee":
            self._chat_line(
                f"[Referee] decision: **{payload.get('decision', '?')}** — "
                f"{payload.get('reason', '')} "
                f"(rule={payload.get('rule', '')})", "stage")

    def _on_ask(self) -> None:
        question = self.chat_entry.get().strip()
        if not question:
            return
        rec = self._selected()
        if rec is None:
            self._chat_line("Select a case first.", "error")
            return
        self.chat_entry.delete(0, tk.END)
        self._chat_line(f"You: {question}", "user")
        self._run_thread(self._ask_worker, rec["_index"], question)

    @staticmethod
    def _ask_worker(index: int, question: str) -> None:
        from control.doctor_qa import answer  # noqa: E402

        try:
            payload = answer(question, record_index=index)
        except Exception as exc:  # noqa: BLE001 - report to the UI
            App._queue().put(("chat_done", {"ok": False, "text": str(exc)}))
            return
        text = payload.get("answer", "")
        if payload.get("cites"):
            text += "\n\nSources: " + "; ".join(payload["cites"])
        if payload.get("mode") != "llm":
            text += "\n\n(mode: deterministic fallback)"
        App._queue().put(("chat_done", {"ok": True, "text": text}))

    def _on_chat_done(self, payload: dict) -> None:
        prefix = "Assistant: " if payload["ok"] else "Error: "
        self._chat_line(prefix + payload["text"],
                        "assist" if payload["ok"] else "error")

    def _on_test_system(self) -> None:
        runner = ROOT_DIR / "tools" / "run_isic2019_e2e_gui.py"
        try:
            subprocess.Popen(
                [sys.executable, str(runner)], cwd=str(ROOT_DIR))
        except OSError as exc:
            messagebox.showerror("Test System", str(exc))

    def _position_main_paned(self) -> None:
        paned = getattr(self, "_main_paned", None)
        if paned is None:
            return
        width = self.winfo_width()
        if width < 200:
            self.after(200, self._position_main_paned)
            return
        try:
            pos = max(200, int(width / 4))
            paned.sashpos(0, pos)
        except tk.TclError as exc:
            print("SASHPOS error", exc, flush=True)

    def _on_stop(self) -> None:
        """Shut the system down."""
        self.destroy()

    # ----- chain avatars -----
    def _reset_stages(self) -> None:
        self._stage_labels = {key: label for key, label in STAGES}
        self._stage_order = [key for key, _ in STAGES]
        self._stage_state = {key: {"active": False, "sub": ""}
                             for key in self._stage_order}

    def _draw_chain(self) -> None:
        canvas = self.chain
        canvas.delete("all")
        width = max(canvas.winfo_width(), 200)
        height = max(canvas.winfo_height(), 120)
        n = len(self._stage_order)
        radius = 30
        margin = 60
        step = (width - 2 * margin) / (n - 1) if n > 1 else 0
        y = height / 2 - 10
        points = []
        for i, key in enumerate(self._stage_order):
            points.append((margin + i * step, y))
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            canvas.create_line(x1, y1, x2, y2, fill=GRAY_AVATAR, width=3)
        for key, (x, y) in zip(self._stage_order, points):
            label = self._stage_labels.get(key, key)
            state = self._stage_state.get(key, {})
            fill = GREEN_AVATAR if state.get("active") else GRAY_AVATAR
            canvas.create_oval(x - radius, y - radius, x + radius,
                               y + radius, fill=fill, outline="")
            canvas.create_text(x, y, text=label[0], fill="white",
                               font=("TkDefaultFont", 14, "bold"))
            canvas.create_text(x, y + radius + 12, text=label, fill=TEXT,
                               font=("TkDefaultFont", 9, "bold"))
            if state.get("sub"):
                canvas.create_text(x, y + radius + 26, text=state["sub"],
                                   fill=MUTED, font=("TkDefaultFont", 8))

    def _activate(self, key: str, sub: str = "") -> None:
        if key in self._stage_state:
            self._stage_state[key] = {"active": True, "sub": sub[:40]}
            self._draw_chain()

    def _apply_stage(self, stage: str, payload: dict) -> None:
        self._log_stage(stage, payload)
        if stage == "quality":
            self._activate("quality",
                           str(payload.get("verdict", "")))
            self.main_status_var.set("Quality done — Brain steering…")
        elif stage == "brain":
            self._activate("brain",
                           f"steer {payload.get('session', '?')}")
            self.main_status_var.set(
                f"Brain steer {payload.get('session', '?')} — "
                "session running…")
        elif stage == "session":
            n = payload.get("n", 0)
            key = f"s{n}"
            if key not in self._stage_state:
                self._stage_labels[key] = f"Session {n}"
                if "critic" in self._stage_order:
                    self._stage_order.insert(
                        self._stage_order.index("critic"), key)
                else:
                    self._stage_order.append(key)
                self._stage_state[key] = {"active": False, "sub": ""}
            self._activate(key, str(payload.get("class", "") or ""))
            self.main_status_var.set(
                f"Session {n} done ({payload.get('class', '?')}) — "
                "Brain steering…")
        elif stage == "critic":
            self._activate("critic", "objected" if payload.get(
                "sustained") else "silent")
            self.main_status_var.set("Critic done — specialists…")
        elif stage == "specialists":
            if not payload.get("triggered"):
                self._stage_state["spec"] = {"active": False,
                                             "sub": "skipped"}
                self._draw_chain()
                self.main_status_var.set("No dilemma — referee counting…")
            else:
                self.main_status_var.set(
                    f"Dilemma: {' vs '.join(payload.get('shortlist', []))}")
        elif stage == "specialist":
            self._activate("spec", str(payload.get("disease", "")))
            self.main_status_var.set(
                f"Advocate for {payload.get('disease', '?')} done…")
        elif stage == "referee":
            self._activate("referee", str(payload.get("decision", "")))
            self.main_status_var.set(
                f"Decision: {payload.get('decision', '?')} — "
                f"{payload.get('rule', '')}")

    # ----- round run -----
    def _run_thread(self, target, *args) -> None:
        threading.Thread(target=target, args=args, daemon=True).start()

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.results.get_nowait()
                if kind == "stage":
                    stage, data = payload
                    self._apply_stage(stage, data)
                elif kind == "round_done":
                    self._on_round_done(payload)
                elif kind == "chat_done":
                    self._on_chat_done(payload)
        except queue.Empty:
            pass
        self.after(200, self._poll)

    def _launch_round(self, careful: bool) -> None:
        rec = self._selected()
        if rec is None:
            messagebox.showinfo("No case", "Select a case first.")
            return
        self.main_case_var.set(
            f"Case {rec['_index']}: {Path(rec['image_path']).stem}")
        self._run_stem = Path(rec["image_path"]).stem
        self._reset_stages()
        self._draw_chain()
        for button in (self.start_btn, self.careful_btn, self.redo_btn):
            button.configure(state=tk.DISABLED)
        mode = "careful" if careful else "standard"
        self.main_status_var.set(f"Round started ({mode}) — Quality…")
        self.status.configure(text=f"Running round {rec['_index']}…")
        self._chat_line(
            f"── Round started on Case {rec['_index']}: "
            f"{Path(rec['image_path']).stem} ({mode}) ──", "sys")
        self._run_thread(self._round_worker, rec, careful,
                         str(self.prompt_path))

    def _on_start(self) -> None:
        self._launch_round(careful=False)

    def _on_careful(self) -> None:
        self._launch_round(careful=True)

    def _on_redo(self) -> None:
        self._launch_round(careful=False)

    @staticmethod
    def _round_worker(rec: dict, careful: bool, prompt_file: str) -> None:
        App._queue().put(("round_done",
                          _safe_run(rec["_index"], prompt_file, careful)))

    @staticmethod
    def _queue() -> queue.Queue:
        return _APP_QUEUE[0]

    def _on_round_done(self, payload: dict) -> None:
        for button in (self.start_btn, self.careful_btn, self.redo_btn):
            button.configure(state=tk.NORMAL)
        if payload.get("error"):
            self.main_status_var.set("Round FAILED — see terminal log.")
            self.status.configure(text="Round failed")
            self._chat_line("Round FAILED — see terminal log.", "error")
            return
        self.main_status_var.set(f"Done: {Path(payload['report']).name}")
        self.status.configure(text=f"Done: {Path(payload['report']).name}")
        self._chat_line("── Round complete. Ask a question below, "
                        "or press Stop to shut down. ──", "sys")
        self._refresh_cases()

    def _on_open_report(self) -> None:
        rec = self._selected()
        if rec is None:
            messagebox.showinfo("No case", "Select a case first.")
            return
        path = latest_report(rec["_index"])
        if path is None:
            messagebox.showinfo(
                "No report", "This case has no completed round yet.")
            return
        webbrowser.open(path.as_uri())

    # ----- case card -----
    def _case_card(self) -> ttk.Frame:
        card = ttk.Frame(style="Card.TFrame", padding=8)
        self._case_filter = {}
        ttk.Button(card, text="Filter cases…",
                   command=self._on_filter_cases).pack(fill=tk.X, pady=(4, 6))
        cols = ("case", "status")
        self.cases = ttk.Treeview(card, columns=cols, show="headings",
                                  height=14, selectmode="browse")
        self.cases.heading("case", text="Case")
        self.cases.heading("status", text="Report")
        self.cases.column("case", width=220)
        self.cases.column("status", width=60, anchor=tk.CENTER)
        self.cases.pack(fill=tk.BOTH, expand=True)
        self.cases.bind("<<TreeviewSelect>>", self._on_case)
        self.preview = ttk.Label(card, text="Select a case",
                                 style="Card.TLabel", anchor=tk.CENTER)
        self.preview.pack(pady=6)
        meta_frame = ttk.Frame(card)
        meta_frame.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.meta_text = tk.Text(meta_frame, height=8, wrap=tk.WORD,
                                 bg=CARD, relief=tk.FLAT)
        meta_scroll = ttk.Scrollbar(meta_frame, command=self.meta_text.yview)
        self.meta_text.configure(yscrollcommand=meta_scroll.set)
        meta_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.meta_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.meta_text.configure(state=tk.DISABLED)
        ttk.Button(card, text="Import image…",
                   command=self._on_import_image).pack(
            fill=tk.X, pady=(8, 0))
        ttk.Button(card, text="Import folder…",
                   command=self._on_import_folder).pack(
            fill=tk.X, pady=(4, 0))
        return card

    def _on_import_image(self) -> None:
        dialog = tk.Toplevel(self)
        dialog.title("Import image")
        dialog.transient(self)
        dialog.grab_set()

        image_var = tk.StringVar()
        patient_var = tk.StringVar(value="GUI")
        age_var = tk.StringVar()
        sex_var = tk.StringVar(value="female")
        site_var = tk.StringVar()

        body = ttk.Frame(dialog, padding=10)
        body.pack(fill=tk.BOTH, expand=True)

        row = ttk.Frame(body)
        row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(row, text="Image").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=image_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 6))
        ttk.Button(row, text="Browse…", command=lambda: self._pick_into(
            image_var, dialog)).pack(side=tk.LEFT)

        grid = ttk.Frame(body)
        grid.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(grid, text="Patient").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(grid, textvariable=patient_var, width=12).grid(
            row=0, column=1, sticky=tk.W, padx=(4, 10))
        ttk.Label(grid, text="Age").grid(row=0, column=2, sticky=tk.W)
        ttk.Entry(grid, textvariable=age_var, width=6).grid(
            row=0, column=3, sticky=tk.W, padx=(4, 10))
        ttk.Label(grid, text="Sex").grid(row=0, column=4, sticky=tk.W)
        ttk.Combobox(grid, textvariable=sex_var, width=10,
                     values=("female", "male", "other")).grid(
            row=0, column=5, sticky=tk.W, padx=(4, 10))
        ttk.Label(grid, text="Site").grid(row=1, column=0, sticky=tk.W,
                                          pady=(6, 0))
        ttk.Entry(grid, textvariable=site_var, width=30).grid(
            row=1, column=1, columnspan=5, sticky=tk.W, padx=(4, 10),
            pady=(6, 0))
        ttk.Label(grid, text="Ground truth").grid(row=2, column=0, sticky=tk.W,
                                                 pady=(6, 0))
        ground_truth_var = tk.StringVar(value="")
        ttk.Combobox(grid, textvariable=ground_truth_var, width=28,
                     values=["", *list(DX_TO_CLASS.values()), "UNK"]).grid(
            row=2, column=1, columnspan=5, sticky=tk.W, padx=(4, 10),
            pady=(6, 0))

        def add() -> None:
            raw_image = image_var.get().strip()
            if not raw_image:
                messagebox.showerror("Missing image",
                                     "Choose an image first.", parent=dialog)
                return
            image = Path(raw_image).expanduser()
            if not image.is_absolute():
                image = ROOT_DIR / image
            image = image.resolve()
            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                messagebox.showerror(
                    "Invalid image", f"Not a readable image file: {image}",
                    parent=dialog)
                return
            metadata: dict = {}
            patient = patient_var.get().strip()
            if patient:
                metadata["patient_id"] = patient
            age_raw = age_var.get().strip()
            if age_raw:
                try:
                    age = int(age_raw)
                except ValueError:
                    messagebox.showerror("Invalid age",
                                         "Age must be an integer.",
                                         parent=dialog)
                    return
                if not 0 <= age <= 120:
                    messagebox.showerror("Invalid age",
                                         "Age must be between 0 and 120.",
                                         parent=dialog)
                    return
                metadata["age"] = age
            sex = sex_var.get().strip()
            if sex:
                metadata["sex"] = sex
            site = site_var.get().strip()
            if site:
                metadata["site"] = site
            ground_truth = ground_truth_var.get().strip()
            if ground_truth:
                metadata["ground_truth"] = ground_truth
            try:
                from PIL import Image as PILImage
                PILImage.open(image).verify()
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Invalid image",
                                     f"Cannot open image: {exc}",
                                     parent=dialog)
                return
            self.custom_records.append(
                {"image_path": str(image), "metadata": metadata})
            self._persist_cases()
            self._refresh_cases()
            index = len(self.project_records) + len(self.custom_records) - 1
            try:
                self.cases.selection_set(str(index))
                self.cases.see(str(index))
            except tk.TclError:
                pass
            self.status.configure(text=f"Custom case added: {image.stem}")
            dialog.destroy()

        buttons = ttk.Frame(body)
        buttons.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(buttons, text="Add", command=add).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Cancel",
                   command=dialog.destroy).pack(side=tk.LEFT, padx=8)

    def _on_import_folder(self) -> None:
        folder = filedialog.askdirectory(title="Select image folder")
        if not folder:
            return
        folder = Path(folder).expanduser().resolve()
        records, message = self._load_folder_records(folder)
        if not records:
            messagebox.showerror("Import folder", message or "No images found.")
            return
        self.custom_records.extend(records)
        self.dataset_dir = folder
        self.dataset_dir_var.set(str(folder))
        self._persist_cases()
        self._refresh_cases()
        index = len(self.project_records) + len(self.custom_records) - 1
        try:
            self.cases.selection_set(str(index))
            self.cases.see(str(index))
        except tk.TclError:
            pass
        self.status.configure(
            text=f"Imported {len(records)} case(s) from {folder.name}")

    @staticmethod
    def _load_folder_records(folder: Path) -> tuple[list[dict], str]:
        image_paths = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not image_paths:
            return [], "No supported images found in the selected folder."

        metadata_by_name: dict[str, dict] = {}
        # JSON metadata: list of records or {"cases": [...]}.
        for json_name in ("metadata.json", "cases.json", "records.json"):
            json_path = folder / json_name
            if json_path.is_file():
                try:
                    payload = json.loads(json_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(payload, dict):
                    payload = payload.get("cases", payload.get("records", []))
                if isinstance(payload, list):
                    for item in payload:
                        if not isinstance(item, dict):
                            continue
                        name = item.get("image") or item.get("filename") or item.get("image_path")
                        if not isinstance(name, str):
                            continue
                        meta = item.get("metadata")
                        if not isinstance(meta, dict):
                            meta = {
                                k: v for k, v in item.items()
                                if k not in {"image", "filename", "image_path", "metadata"}
                            }
                        metadata_by_name[Path(name).name] = dict(meta or {})
                break
        # CSV metadata: image/filename column plus metadata columns.
        if not metadata_by_name:
            for csv_name in ("metadata.csv", "cases.csv", "records.csv"):
                csv_path = folder / csv_name
                if csv_path.is_file():
                    try:
                        import csv as _csv
                        with csv_path.open(encoding="utf-8", newline="") as handle:
                            reader = _csv.DictReader(handle)
                            for row in reader:
                                name = (row.get("image") or row.get("filename")
                                        or row.get("image_path"))
                                if not name:
                                    continue
                                meta = {
                                    k: v for k, v in row.items()
                                    if k not in {"image", "filename", "image_path"}
                                    and v not in (None, "")
                                }
                                age = meta.get("age")
                                if isinstance(age, str):
                                    try:
                                        meta["age"] = int(age)
                                    except ValueError:
                                        pass
                                metadata_by_name[Path(name).name] = meta
                    except (OSError, ValueError):
                        pass
                    break

        records = []
        for image_path in image_paths:
            meta = dict(metadata_by_name.get(image_path.name, {}))
            records.append({
                "image_path": str(image_path),
                "metadata": meta,
            })
        if metadata_by_name:
            message = f"Loaded {len(records)} image(s) with metadata."
        else:
            message = (f"Loaded {len(records)} image(s) without metadata "
                       f"(no metadata file found).")
        return records, message

    def _pick_into(self, variable: tk.StringVar, parent: tk.Toplevel) -> None:
        path = filedialog.askopenfilename(
            parent=parent,
            title="Select a dermoscopy image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff "
                                  "*.webp"),
                       ("All files", "*.*")])
        if path:
            variable.set(path)

    def _on_pick_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a dermoscopy image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff "
                                  "*.webp"),
                       ("All files", "*.*")])
        if path:
            self.image_var.set(path)

    def _on_add_case(self) -> None:
        raw_image = self.image_var.get().strip()
        if not raw_image:
            messagebox.showerror("Missing image", "Choose an image first.")
            return
        image = Path(raw_image).expanduser()
        if not image.is_absolute():
            image = (ROOT_DIR / image)
        image = image.resolve()
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            messagebox.showerror(
                "Invalid image",
                f"Not a readable image file: {image}")
            return
        metadata: dict = {}
        patient = self.patient_var.get().strip()
        if patient:
            metadata["patient_id"] = patient
        age_raw = self.age_var.get().strip()
        if age_raw:
            try:
                age = int(age_raw)
            except ValueError:
                messagebox.showerror("Invalid age", "Age must be an integer.")
                return
            if not 0 <= age <= 120:
                messagebox.showerror("Invalid age",
                                     "Age must be between 0 and 120.")
                return
            metadata["age"] = age
        sex = self.sex_var.get().strip()
        if sex:
            metadata["sex"] = sex
        site = self.site_var.get().strip()
        if site:
            metadata["site"] = site
        record = {"image_path": str(image), "metadata": metadata}
        try:
            Image.open(image).verify()
        except Exception as exc:  # noqa: BLE001 - reject unreadable files
            messagebox.showerror("Invalid image", f"Cannot open image: {exc}")
            return
        self.custom_records.append(record)
        self._persist_cases()
        self._refresh_cases()
        index = len(self.project_records) + len(self.custom_records) - 1
        try:
            self.cases.selection_set(str(index))
            self.cases.see(str(index))
        except tk.TclError:
            pass
        self.image_var.set("")
        self.age_var.set("")
        self.site_var.set("")
        self.status.configure(text=f"Custom case added: {image.stem}")

    def _on_remove_case(self) -> None:
        rec = self._selected()
        if rec is None or not rec.get("_custom"):
            messagebox.showinfo(
                "Nothing to remove",
                "Select a custom case first (demo cases are read-only).")
            return
        stem = Path(rec["image_path"]).stem
        if not messagebox.askyesno(
                "Remove custom case",
                f"Remove custom case {stem} from the GUI list?"):
            return
        position = rec["_index"] - len(self.project_records)
        del self.custom_records[position]
        self._persist_cases()
        self._refresh_cases()
        self.status.configure(text=f"Removed custom case {stem}")

    # ----- cases -----
    def _selected(self) -> dict | None:
        sel = self.cases.selection()
        if not sel:
            return None
        index = int(sel[0])
        for rec in self.records:
            if rec["_index"] == index:
                return rec
        return None

    def _quality_pass(self, image_path: str) -> bool:
        cache = getattr(self, "_quality_cache", None)
        if cache is None:
            cache = {}
            self._quality_cache = cache
        if image_path in cache:
            return cache[image_path]
        full_path = Path(image_path)
        if not full_path.is_absolute():
            full_path = ROOT_DIR / full_path
        try:
            from tools.runtime import ensure_runtime

            ensure_runtime(("cv2", "numpy"))
            from tools.quality_gate import assess

            result = assess(str(full_path))
            ok = bool(result.get("quality_pass", False))
        except Exception:  # noqa: BLE001
            ok = True
        cache[image_path] = ok
        return ok

    def _filtered(self) -> list[dict]:
        criteria = getattr(self, "_case_filter", {}) or {}
        text = str(criteria.get("text") or "").strip().lower()
        ground_truth = criteria.get("ground_truth")
        sex = criteria.get("sex")
        age_min = criteria.get("age_min")
        age_max = criteria.get("age_max")
        quality_pass = criteria.get("quality_pass")

        def matches(rec: dict) -> bool:
            stem = Path(rec["image_path"]).stem.lower()
            meta = rec.get("metadata") or {}
            if text and text not in stem and text not in str(
                    meta.get("patient_id", "")).lower():
                return False
            if ground_truth and meta.get("ground_truth") != ground_truth:
                return False
            if sex and meta.get("sex") != sex:
                return False
            age = meta.get("age")
            if age_min is not None or age_max is not None:
                try:
                    age_value = int(age)
                except (TypeError, ValueError):
                    return False
                if age_min is not None and age_value < age_min:
                    return False
                if age_max is not None and age_value > age_max:
                    return False
            if quality_pass and not self._quality_pass(rec.get("image_path", "")):
                return False
            return True

        return [r for r in self.records if matches(r)]

    def _on_filter_cases(self) -> None:
        dialog = tk.Toplevel(self)
        dialog.title("Filter cases")
        dialog.transient(self)
        dialog.grab_set()

        current = getattr(self, "_case_filter", {}) or {}
        text_var = tk.StringVar(value=current.get("text") or "")
        ground_truth_var = tk.StringVar(value=current.get("ground_truth") or "")
        sex_var = tk.StringVar(value=current.get("sex") or "")
        age_min_var = tk.StringVar(
            value="" if current.get("age_min") is None else str(current.get("age_min")))
        age_max_var = tk.StringVar(
            value="" if current.get("age_max") is None else str(current.get("age_max")))
        quality_var = tk.BooleanVar(value=bool(current.get("quality_pass")))

        body = ttk.Frame(dialog, padding=10)
        body.pack(fill=tk.BOTH, expand=True)

        ttk.Label(body, text="Text").grid(row=0, column=0, sticky=tk.W, pady=4)
        ttk.Entry(body, textvariable=text_var, width=30).grid(
            row=0, column=1, sticky=tk.W, pady=4)

        ttk.Label(body, text="Ground truth").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Combobox(body, textvariable=ground_truth_var, width=28,
                     values=["", *list(DX_TO_CLASS.values()), "UNK"]).grid(
            row=1, column=1, sticky=tk.W, pady=4)

        ttk.Label(body, text="Sex").grid(row=2, column=0, sticky=tk.W, pady=4)
        ttk.Combobox(body, textvariable=sex_var, width=12,
                     values=["", "female", "male", "other"]).grid(
            row=2, column=1, sticky=tk.W, pady=4)

        ttk.Label(body, text="Age min").grid(row=3, column=0, sticky=tk.W, pady=4)
        ttk.Entry(body, textvariable=age_min_var, width=8).grid(
            row=3, column=1, sticky=tk.W, pady=4)
        ttk.Label(body, text="Age max").grid(row=4, column=0, sticky=tk.W, pady=4)
        ttk.Entry(body, textvariable=age_max_var, width=8).grid(
            row=4, column=1, sticky=tk.W, pady=4)
        ttk.Checkbutton(body, text="Quality gate pass only",
                        variable=quality_var).grid(row=5, column=0, columnspan=2,
                                                  sticky=tk.W, pady=4)

        def apply_filter() -> None:
            age_min = None
            age_max = None
            try:
                if age_min_var.get().strip():
                    age_min = int(age_min_var.get().strip())
                if age_max_var.get().strip():
                    age_max = int(age_max_var.get().strip())
            except ValueError:
                messagebox.showerror("Invalid filter", "Age bounds must be integers.",
                                     parent=dialog)
                return
            self._case_filter = {
                "text": text_var.get().strip(),
                "ground_truth": ground_truth_var.get().strip() or None,
                "sex": sex_var.get().strip() or None,
                "age_min": age_min,
                "age_max": age_max,
                "quality_pass": bool(quality_var.get()),
            }
            self._refresh_cases()
            dialog.destroy()

        def clear_filter() -> None:
            self._case_filter = {}
            self._refresh_cases()
            dialog.destroy()

        buttons = ttk.Frame(body)
        buttons.grid(row=6, column=0, columnspan=2, sticky=tk.W, pady=(8, 0))
        ttk.Button(buttons, text="Apply", command=apply_filter).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Clear", command=clear_filter).pack(
            side=tk.LEFT, padx=8)
        ttk.Button(buttons, text="Cancel",
                   command=dialog.destroy).pack(side=tk.LEFT)

    def _refresh_cases(self) -> None:
        if hasattr(self, "case_count_var"):
            self.case_count_var.set(f"{len(self.records)} cases")
        if not hasattr(self, "cases"):
            return  # search box initialised before the treeview
        keep = self._selected()
        self.cases.delete(*self.cases.get_children())
        for rec in self._filtered():
            meta = rec.get("metadata", {})
            done = "●" if latest_report(rec["_index"]) else "○"
            name = Path(rec["image_path"]).stem
            if rec.get("_custom"):
                name = f"{name} *"
            self.cases.insert("", tk.END, iid=str(rec["_index"]), values=(
                name, done))
        if keep is not None:
            try:
                self.cases.selection_set(str(keep["_index"]))
            except tk.TclError:
                pass

    def _lookup_metadata(self, image_path: str) -> dict:
        cache = getattr(self, "_metadata_cache", None)
        if cache is None:
            cache = {}
            self._metadata_cache = cache
        if image_path in cache:
            return dict(cache[image_path])
        stem = Path(image_path).stem
        metadata: dict = {}
        # ISIC2019 challenge test ground truth.
        gt_path = ROOT_DIR / "dataset" / "ISIC2019_challenge_test" / "ISIC_2019_Test_GroundTruth.csv"
        if gt_path.is_file():
            try:
                import csv as _csv
                from control.eval import DX_TO_CLASS as _DX
                with gt_path.open(encoding="utf-8", newline="") as handle:
                    for row in _csv.DictReader(handle):
                        if (row.get("image") or "").strip() != stem:
                            continue
                        def _is_one(value):
                            try:
                                return float(value or 0) == 1.0
                            except ValueError:
                                return False
                        positives = [name for code, name in _DX.items()
                                     if _is_one(row.get(code))]
                        is_unk = _is_one(row.get("UNK"))
                        if len(positives) == 1 and not is_unk:
                            metadata["ground_truth"] = positives[0]
                        elif not positives and is_unk:
                            metadata["ground_truth"] = "UNK"
                        break
            except (OSError, ValueError):
                pass
        # ISIC training metadata (full/test) when the image stem matches.
        for meta_name in ("ISIC_2019_Training_Metadata.csv",):
            for base in ("ISIC2019_full", "ISIC2019_test"):
                meta_path = ROOT_DIR / "dataset" / base / meta_name
                if not meta_path.is_file():
                    continue
                try:
                    import csv as _csv
                    with meta_path.open(encoding="utf-8", newline="") as handle:
                        for row in _csv.DictReader(handle):
                            if (row.get("image") or "").strip() != stem:
                                continue
                            if row.get("age_approx") not in (None, ""):
                                try:
                                    metadata["age"] = int(float(row["age_approx"]))
                                except ValueError:
                                    metadata["age_approx"] = row["age_approx"]
                            if row.get("sex") not in (None, ""):
                                metadata["sex"] = row["sex"]
                            if row.get("anatom_site_general") not in (None, ""):
                                metadata["anatom_site"] = row["anatom_site_general"]
                            break
                except (OSError, ValueError):
                    pass
        cache[image_path] = metadata
        return dict(metadata)

    def _on_case(self, _event=None) -> None:
        rec = self._selected()
        if rec is None:
            return
        if getattr(self, "main_case_var", None) is not None:
            self.main_case_var.set(
                f"Case {rec['_index']}: {Path(rec['image_path']).stem}")
        looked_up = self._lookup_metadata(rec.get("image_path", ""))
        merged = dict(looked_up)
        merged.update(rec.get("metadata") or {})
        record = {
            "image_path": rec.get("image_path"),
            "metadata": merged,
        }
        self.meta_text.configure(state=tk.NORMAL)
        self.meta_text.delete("1.0", tk.END)
        self.meta_text.insert(
            tk.END, json.dumps(record, indent=2, ensure_ascii=False))
        self.meta_text.configure(state=tk.DISABLED)
        self.status.configure(
            text=f"Case {rec['_index']}: {Path(rec['image_path']).stem}")
        try:
            # No ImageTk on this runtime: PPM round-trip, natively readable.
            image_path = Path(rec["image_path"])
            if not image_path.is_absolute():
                image_path = ROOT_DIR / image_path
            img = Image.open(image_path).convert("RGB")
            img.thumbnail(THUMB_SIZE)
            img.save(self.preview_file, "PPM")
            self.photo = tk.PhotoImage(file=str(self.preview_file))
            self.preview.configure(image=self.photo, text="")
        except Exception as exc:  # noqa: BLE001 - preview is best-effort
            self.preview.configure(text=f"Preview failed: {exc}")


_APP_QUEUE: list[queue.Queue] = []


def _safe_run(index: int, prompt_file: str | None = None,
              careful: bool = False):
    try:
        from orchestrator import run_round  # noqa: E402

        def _emit(stage: str, payload: dict) -> None:
            App._queue().put(("stage", (stage, payload)))

        kwargs = {"on_stage": _emit, "careful": careful}
        if prompt_file:
            kwargs["prompt_file"] = prompt_file
        return {"report": str(run_round(index, **kwargs))}
    except Exception as exc:  # noqa: BLE001 - marshalled to the UI
        return {"error": str(exc)[:500]}


def main() -> None:
    app = App()
    _APP_QUEUE.append(app.results)
    app.mainloop()


if __name__ == "__main__":
    main()
