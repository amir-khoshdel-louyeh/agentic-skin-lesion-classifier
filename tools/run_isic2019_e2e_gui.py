"""Tkinter UI for selecting, running, resuming, and reviewing ISIC2019 cases."""

from __future__ import annotations

import json
import os
import re
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import tkinter as tk

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
TOOLS_DIR = Path(__file__).resolve().parent
RUNNER = TOOLS_DIR / "run_isic2019_e2e.py"

from control.eval import DX_TO_CLASS  # noqa: E402
from run_isic2019_e2e import (  # noqa: E402
    DEFAULT_STATE,
    blur_variance,
    discover_cases,
    read_journal,
    write_confusion_outputs,
)


class DatasetRunnerGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ISIC2019 End-to-End Test Runner")
        self.geometry("1120x820")
        self.minsize(900, 650)
        try:
            self.attributes("-zoomed", True)
        except tk.TclError:
            try:
                self.state("zoomed")
            except tk.TclError:
                self.geometry(
                    f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}+0+0")

        self.process: subprocess.Popen | None = None
        self.events: queue.Queue = queue.Queue()
        self.class_counts: dict[str, int] = {}
        self.state_header: dict | None = None

        self.mode = tk.StringVar(value="exact")
        self.state_path = tk.StringVar(value=str(DEFAULT_STATE))
        self.limit = tk.StringVar()
        self.seed = tk.StringVar()
        self.agent_id = tk.StringVar(value="main")
        self.agent_model = tk.StringVar()
        self.strict_models = tk.BooleanVar(value=False)
        self.high_quality = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Loading dataset metadata…")
        self.quota_vars: dict[str, tk.StringVar] = {}
        self.quota_widgets: list[ttk.Widget] = []

        self._build_ui()
        self._load_dataset()
        self._load_state()
        self.after(150, self._drain_events)

    def _build_ui(self) -> None:
        controls = ttk.LabelFrame(self, text="Dataset run")
        controls.pack(fill=tk.X, padx=10, pady=8)
        controls.columnconfigure(1, weight=1)

        ttk.Label(controls, text="Run state").grid(
            row=0, column=0, padx=6, pady=5, sticky=tk.W
        )
        ttk.Entry(controls, textvariable=self.state_path).grid(
            row=0, column=1, padx=6, pady=5, sticky=tk.EW
        )
        ttk.Button(controls, text="Browse…", command=self._browse_state).grid(
            row=0, column=2, padx=6, pady=5
        )
        ttk.Button(controls, text="Load state", command=self._load_state).grid(
            row=0, column=3, padx=6, pady=5
        )

        mode_frame = ttk.Frame(controls)
        mode_frame.grid(row=1, column=0, columnspan=4, sticky=tk.W, padx=6)
        ttk.Label(mode_frame, text="Selection:").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(
            mode_frame,
            text="Random — all images, including UNK",
            variable=self.mode,
            value="random",
            command=self._update_quota_state,
        ).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(
            mode_frame,
            text="Exact — class quotas (excludes UNK)",
            variable=self.mode,
            value="exact",
            command=self._update_quota_state,
        ).pack(side=tk.LEFT, padx=4)

        self.quota_frame = ttk.LabelFrame(controls, text="Exact class quotas")
        self.quota_frame.grid(
            row=2, column=0, columnspan=4, sticky=tk.EW, padx=6, pady=5
        )
        for index, (code, class_name) in enumerate(DX_TO_CLASS.items()):
            row, col = divmod(index, 4)
            available = ttk.Label(
                self.quota_frame, text=f"{code} ({class_name})"
            )
            available.grid(row=row * 2, column=col * 2, padx=6, pady=(4, 0),
                           sticky=tk.W)
            value = tk.StringVar(value="20")
            self.quota_vars[code] = value
            spin = ttk.Spinbox(
                self.quota_frame, from_=0, to=100000, textvariable=value,
                width=7,
            )
            spin.grid(row=row * 2 + 1, column=col * 2, padx=6, pady=(0, 5),
                      sticky=tk.W)
            self.quota_widgets.append(spin)
            count_label = ttk.Label(self.quota_frame, text="available: —")
            count_label.grid(row=row * 2 + 1, column=col * 2 + 1,
                             padx=(0, 8), pady=(0, 5), sticky=tk.W)
            setattr(self, f"available_{code}", count_label)

        run_options = ttk.Frame(controls)
        run_options.grid(row=3, column=0, columnspan=4, sticky=tk.EW, padx=6)
        ttk.Label(run_options, text="Limit per launch (blank = all)").pack(
            side=tk.LEFT
        )
        ttk.Entry(run_options, textvariable=self.limit, width=9).pack(
            side=tk.LEFT, padx=(5, 14)
        )
        ttk.Label(run_options, text="Seed").pack(side=tk.LEFT)
        ttk.Entry(run_options, textvariable=self.seed, width=14).pack(
            side=tk.LEFT, padx=(5, 14)
        )
        ttk.Label(run_options, text="Agent ID").pack(side=tk.LEFT)
        ttk.Entry(run_options, textvariable=self.agent_id, width=10).pack(
            side=tk.LEFT, padx=(5, 14)
        )
        ttk.Label(run_options, text="Agent model (optional)").pack(side=tk.LEFT)
        ttk.Entry(run_options, textvariable=self.agent_model, width=22).pack(
            side=tk.LEFT, padx=5
        )
        ttk.Checkbutton(
            run_options, text="Strict models", variable=self.strict_models
        ).pack(side=tk.LEFT, padx=8)
        ttk.Checkbutton(
            run_options, text="High quality only (blur≥60)",
            variable=self.high_quality, command=self._load_dataset
        ).pack(side=tk.LEFT, padx=8)

        actions = ttk.Frame(controls)
        actions.grid(row=4, column=0, columnspan=4, sticky=tk.EW, padx=6, pady=5)
        self.start_button = ttk.Button(
            actions, text="Start / Resume", command=self._start
        )
        self.start_button.pack(side=tk.LEFT)
        self.stop_button = ttk.Button(
            actions, text="Stop / resume later", command=self._stop,
            state=tk.DISABLED,
        )
        self.stop_button.pack(side=tk.LEFT, padx=8)
        ttk.Button(actions, text="Refresh matrices",
                   command=self._refresh_matrices).pack(side=tk.LEFT)
        ttk.Label(actions, textvariable=self.status).pack(
            side=tk.LEFT, padx=12
        )

        progress_frame = ttk.Frame(controls)
        progress_frame.grid(row=5, column=0, columnspan=4, sticky=tk.EW, padx=6, pady=5)
        self.progress_label = ttk.Label(progress_frame, text="Progress: 0/0")
        self.progress_label.pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(
            progress_frame, mode="determinate", maximum=1, value=0
        )
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)

        self.log = tk.Text(self, height=12, wrap=tk.WORD, state=tk.DISABLED)
        self.log.pack(fill=tk.BOTH, expand=False, padx=10, pady=(0, 8))

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.triage_tree = self._make_matrix_tab(
            "Screening decisions",
            "Actual malignant classes (melanoma, SCC, BCC) vs the rest; "
            "inconclusive cases are retained as abstentions.",
        )
        self.class_tree = self._make_matrix_tab(
            "8-class outcomes",
            "For a benign referee result, the final class is shown; suspicious "
            "and inconclusive are separate outputs.",
        )

    def _make_matrix_tab(self, title: str, description: str) -> ttk.Treeview:
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text=title)
        ttk.Label(frame, text=description, wraplength=950).pack(
            anchor=tk.W, padx=8, pady=6
        )
        table_frame = ttk.Frame(frame)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)
        tree = ttk.Treeview(table_frame, show="headings", height=12)
        x_scroll = ttk.Scrollbar(
            table_frame, orient=tk.HORIZONTAL, command=tree.xview
        )
        y_scroll = ttk.Scrollbar(
            table_frame, orient=tk.VERTICAL, command=tree.yview
        )
        tree.configure(xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set)
        tree.grid(row=0, column=0, sticky=tk.NSEW)
        y_scroll.grid(row=0, column=1, sticky=tk.NS)
        x_scroll.grid(row=1, column=0, sticky=tk.EW)
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        return tree

    def _load_dataset(self) -> None:
        if getattr(self, "_dataset_loading", False):
            return
        self._dataset_loading = True
        self.start_button.configure(state=tk.DISABLED)
        self.status.set("Loading dataset metadata…")
        threading.Thread(
            target=self._load_dataset_worker,
            args=(self.high_quality.get(),),
            daemon=True,
        ).start()

    def _load_dataset_worker(self, high_quality: bool) -> None:
        try:
            cases, _ = discover_cases()
            if high_quality:
                filtered = []
                for case in cases:
                    if blur_variance(ROOT_DIR / case["image_path"]) >= 60.0:
                        filtered.append(case)
                cases = filtered
            counts = {
                code: sum(case["truth"] == name for case in cases)
                for code, name in DX_TO_CLASS.items()
            }
            unknown = sum(case["truth"] == "UNK" for case in cases)
            self.after(
                0, self._finish_load_dataset, cases, counts, unknown, None
            )
        except Exception as exc:  # noqa: BLE001 - report to the UI
            self.after(0, self._finish_load_dataset, None, None, 0, exc)

    def _finish_load_dataset(self, cases, counts, unknown, exc) -> None:
        self._dataset_loading = False
        if exc is not None:
            self.status.set(f"Dataset load failed: {exc}")
            self.start_button.configure(state=tk.DISABLED)
            messagebox.showerror("Dataset error", str(exc))
            return
        self.class_counts = counts
        for code, count in self.class_counts.items():
            getattr(self, f"available_{code}").configure(
                text=f"available: {count}"
            )
            current = self.quota_vars[code].get().strip()
            try:
                value = int(current)
            except ValueError:
                value = None
            if current == "" or value is None or value < 0 or value > count:
                self.quota_vars[code].set(str(min(20, count)))
            for widget in self.quota_widgets:
                if str(widget.cget("textvariable")) == str(self.quota_vars[code]):
                    widget.configure(to=count)
        self.status.set(
            f"{len(cases)} images; {sum(self.class_counts.values())} labelled; "
            f"{unknown} UNK"
        )
        self.start_button.configure(state=tk.NORMAL)
        self._update_quota_state()

    def _state_file(self) -> Path:
        path = Path(self.state_path.get()).expanduser()
        return path if path.is_absolute() else ROOT_DIR / path

    def _browse_state(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Choose run state journal",
            initialdir=str(ROOT_DIR / "report"),
            initialfile="isic2019_challenge_test_e2e.jsonl",
            defaultextension=".jsonl",
            filetypes=[("Run journal", "*.jsonl"), ("All files", "*.*")],
        )
        if path:
            self.state_path.set(path)
            self._load_state()

    def _load_state(self) -> None:
        self.state_header = None
        path = self._state_file()
        if not path.exists():
            self.status.set("New run")
            self._update_progress(0, 0)
            self._update_quota_state()
            return
        try:
            header, completed = read_journal(path)
            if header is None:
                return
            self.state_header = header
            self.mode.set(header["selection_mode"])
            self.agent_id.set(header.get("agent_id", "main"))
            self.agent_model.set(header.get("agent_model") or "")
            self.strict_models.set(bool(header.get("strict_models")))
            self.high_quality.set(header.get("min_blur") is not None)
            if header["selection_mode"] == "exact":
                for code, value in header["quotas"].items():
                    self.quota_vars[code].set(str(value))
            self.seed.set(str(header.get("seed", "")))
            total = header.get("selected_total", len(completed))
            self.status.set(
                f"Resume: {len(completed)}/{total} completed"
            )
            self._update_progress(len(completed), total)
            self._refresh_matrices()
        except Exception as exc:
            messagebox.showerror("Run state error", str(exc))
        self._update_quota_state()

    def _update_quota_state(self) -> None:
        state = (
            tk.NORMAL
            if self.mode.get() == "exact" and self.state_header is None
            else tk.DISABLED
        )
        for widget in self.quota_widgets:
            widget.configure(state=state)

    def _update_progress(self, completed: int, total: int) -> None:
        total = max(1, int(total or 0))
        completed = max(0, min(int(completed or 0), total))
        self.progress.configure(maximum=total, value=completed)
        self.progress_label.configure(text=f"Progress: {completed}/{total}")

    def _start(self) -> None:
        if self.process is not None:
            return
        try:
            state_path = self._state_file()
            header, _ = read_journal(state_path)
            args = [
                sys.executable,
                str(RUNNER),
                "--state",
                str(state_path),
            ]
            if header is not None:
                args.extend(["--selection", header["selection_mode"]])
                if header["selection_mode"] == "exact":
                    for code, count in header["quotas"].items():
                        args.extend(["--quota", f"{code}={count}"])
                args.extend(["--seed", str(header["seed"])])
                self._append_shared_args(args, header)
            else:
                args.extend(["--selection", self.mode.get()])
                if self.mode.get() == "exact":
                    quotas = {}
                    for code, variable in self.quota_vars.items():
                        count = int(variable.get())
                        if count < 0 or count > self.class_counts[code]:
                            raise ValueError(
                                f"{code} quota must be between 0 and "
                                f"{self.class_counts[code]}."
                            )
                        quotas[code] = count
                    if not any(quotas.values()):
                        raise ValueError("At least one class quota must be positive.")
                    for code, count in quotas.items():
                        args.extend(["--quota", f"{code}={count}"])
                if self.seed.get().strip():
                    args.extend(["--seed", str(int(self.seed.get()))])
                args.extend(["--agent-id", self.agent_id.get().strip() or "main"])
                if self.agent_model.get().strip():
                    args.extend(["--agent-model", self.agent_model.get().strip()])
                if self.strict_models.get():
                    args.append("--strict-models")
                if self.high_quality.get():
                    args.extend(["--min-blur", "60"])

            if self.limit.get().strip():
                limit = int(self.limit.get())
                if limit < 1:
                    raise ValueError("Limit must be greater than zero.")
                args.extend(["--limit", str(limit)])
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Invalid run settings", str(exc))
            return

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        try:
            self.process = subprocess.Popen(
                args,
                cwd=ROOT_DIR,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=(os.name == "posix"),
            )
        except OSError as exc:
            self.process = None
            messagebox.showerror("Could not start runner", str(exc))
            return

        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.status.set("Running")
        threading.Thread(target=self._read_process, daemon=True).start()

    @staticmethod
    def _append_shared_args(args: list[str], header: dict) -> None:
        args.extend(["--agent-id", header.get("agent_id", "main")])
        if header.get("agent_model"):
            args.extend(["--agent-model", header["agent_model"]])
        if header.get("strict_models"):
            args.append("--strict-models")
        if header.get("min_blur") is not None:
            args.extend(["--min-blur", str(header["min_blur"])])

    def _read_process(self) -> None:
        assert self.process is not None
        if self.process.stdout is not None:
            for line in self.process.stdout:
                self.events.put(("line", line.rstrip()))
        return_code = self.process.wait()
        self.events.put(("done", return_code))

    def _stop(self) -> None:
        if self.process is None:
            return
        try:
            if os.name == "posix":
                os.killpg(self.process.pid, signal.SIGINT)
            else:
                self.process.send_signal(signal.SIGINT)
            self.status.set("Stopping; current case may need retry on resume")
            self.stop_button.configure(state=tk.DISABLED)
        except OSError as exc:
            messagebox.showerror("Could not stop runner", str(exc))

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "line":
                    self.log.configure(state=tk.NORMAL)
                    self.log.insert(tk.END, payload + "\n")
                    self.log.see(tk.END)
                    self.log.configure(state=tk.DISABLED)
                    if payload.startswith("Completed "):
                        self.status.set(payload)
                        match = re.match(
                            r"Completed (\d+)/(\d+):", payload
                        )
                        if match:
                            self._update_progress(
                                int(match.group(1)), int(match.group(2))
                            )
                            self._refresh_matrices()
                elif kind == "done":
                    self.process = None
                    self.start_button.configure(state=tk.NORMAL)
                    self.stop_button.configure(state=tk.DISABLED)
                    self.status.set(
                        "Finished" if payload == 0 else f"Stopped/failed ({payload})"
                    )
                    self._load_state()
                    self._refresh_matrices()
        except queue.Empty:
            pass
        self.after(150, self._drain_events)

    def _refresh_matrices(self) -> None:
        state_path = self._state_file()
        if not state_path.exists():
            return
        if getattr(self, "_refreshing", False):
            return
        self._refreshing = True
        try:
            json_path, _, _, _ = write_confusion_outputs(state_path)
            summary = json.loads(json_path.read_text(encoding="utf-8"))
            self._populate_tree(self.triage_tree, summary["triage_matrix"])
            self._populate_tree(
                self.class_tree, summary["class_output_matrix"]
            )
            self._update_progress(
                summary["completed_total"], summary["selected_total"]
            )
            self.status.set(
                f"Confusion matrices: {summary['completed_total']}/"
                f"{summary['selected_total']} cases; "
                f"{summary['unk_excluded_from_matrices']} UNK excluded"
            )
        except Exception as exc:
            messagebox.showerror("Could not build confusion matrix", str(exc))
        finally:
            self._refreshing = False

    @staticmethod
    def _populate_tree(tree: ttk.Treeview, matrix: dict) -> None:
        columns = ["actual", *matrix["columns"]]
        tree.delete(*tree.get_children())
        tree.configure(columns=columns)
        for column in columns:
            tree.heading(column, text=column)
            tree.column(
                column,
                width=160 if column == "actual" else 115,
                minwidth=90,
                stretch=False,
                anchor=tk.CENTER,
            )
        for row in matrix["rows"]:
            tree.insert(
                "",
                tk.END,
                values=[
                    row,
                    *(matrix["counts"][row][name]
                      for name in matrix["columns"]),
                ],
            )


if __name__ == "__main__":
    DatasetRunnerGUI().mainloop()
