"""Run the full ISIC2019 challenge test set through the agentic pipeline.

Completed cases are journaled to JSONL and skipped on restart. A case that
was interrupted before its completion record is written is safely retried.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import secrets
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools.runtime import ensure_runtime  # noqa: E402

ensure_runtime(("cv2", "numpy"))

from control.eval import DX_TO_CLASS  # noqa: E402

TEST_DIR = ROOT_DIR / "dataset" / "ISIC2019_challenge_test"
IMAGE_DIR = TEST_DIR / "ISIC_2019_Test_Input"
GROUND_TRUTH = TEST_DIR / "ISIC_2019_Test_GroundTruth.csv"
DEFAULT_STATE = ROOT_DIR / "report" / "isic2019_challenge_test_e2e.jsonl"
DEMO_PROMPT = ROOT_DIR / "prompt.yaml"
ROUND_PATTERN = re.compile(r"round_(\d+)_.*\.md$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run and resume the full ISIC2019 challenge test set "
                    "through the end-to-end LLM/model pipeline."
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_STATE,
        help="Resume journal path (default: report/isic2019_challenge_test_e2e.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run at most this many not-yet-completed cases (useful for a smoke test).",
    )
    parser.add_argument(
        "--selection",
        choices=("random", "exact"),
        default=None,
        help="Selection mode; omit to answer interactively.",
    )
    parser.add_argument(
        "--quota",
        action="append",
        default=None,
        metavar="CLASS=COUNT",
        help="Exact class quota, repeat once per class (e.g. --quota MEL=20).",
    )
    parser.add_argument(
        "--balanced",
        type=int,
        default=None,
        metavar="TOTAL",
        help="Exact selection of TOTAL cases split evenly across the eight "
             "ISIC classes (e.g. --balanced 16 = 2 per class). Extra cases "
             "go to a seeded random subset of classes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for sampling/order; generated automatically if omitted.",
    )
    parser.add_argument(
        "--agent-id",
        default="main",
        help="OpenClaw agent ID (default: main).",
    )
    parser.add_argument(
        "--agent-model",
        default=None,
        help="Per-run OpenClaw model override, e.g. ollama/qwen3:8b.",
    )
    parser.add_argument(
        "--strict-models",
        action="store_true",
        help="Fail cases if a manifest-listed model artifact is missing.",
    )
    parser.add_argument(
        "--min-blur",
        type=float,
        default=None,
        help="Only include images whose Laplacian blur variance is at least "
             "this value (e.g. 60 for the quality gate).",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Validate and list the dataset size without running inference.",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be greater than zero.")
    try:
        args.quotas = parse_quotas(args.quota)
    except ValueError as exc:
        parser.error(str(exc))
    if args.quota and args.selection != "exact":
        parser.error("--quota requires --selection exact.")
    if args.balanced is not None:
        if args.balanced < 1:
            parser.error("--balanced must be greater than zero.")
        if args.quota:
            parser.error("--balanced and --quota are mutually exclusive.")
        if args.selection not in (None, "exact"):
            parser.error("--balanced requires --selection exact (or omit it).")
    return args


def _is_one(value: str | None) -> bool:
    try:
        return float(value or 0) == 1.0
    except ValueError:
        return False


def discover_cases() -> tuple[list[dict[str, str]], str]:
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")
    if not GROUND_TRUTH.is_file():
        raise FileNotFoundError(f"Ground-truth CSV not found: {GROUND_TRUTH}")

    labels: dict[str, str] = {}
    with GROUND_TRUTH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            stem = row.get("image", "").strip()
            if not stem or stem in labels:
                raise ValueError(f"Missing or duplicate image ID in {GROUND_TRUTH}: {stem!r}")
            positives = [
                class_name for code, class_name in DX_TO_CLASS.items()
                if _is_one(row.get(code))
            ]
            is_unk = _is_one(row.get("UNK"))
            if len(positives) == 1 and not is_unk:
                labels[stem] = positives[0]
            elif not positives and is_unk:
                labels[stem] = "UNK"
            else:
                raise ValueError(
                    f"Expected one diagnosis (or UNK) for {stem}; "
                    f"got {positives!r}, UNK={is_unk}"
                )

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    image_stems = {path.stem for path in images}
    if image_stems != set(labels):
        missing_images = sorted(set(labels) - image_stems)[:5]
        missing_labels = sorted(image_stems - set(labels))[:5]
        raise ValueError(
            "Image/CSV contents do not match. "
            f"Missing images (examples): {missing_images}; "
            f"missing labels (examples): {missing_labels}"
        )

    cases = [
        {
            "stem": image.stem,
            "image_path": image.relative_to(ROOT_DIR).as_posix(),
            "truth": labels[image.stem],
        }
        for image in images
    ]
    fingerprint = hashlib.sha256()
    fingerprint.update(GROUND_TRUTH.read_bytes())
    for image in images:
        stat = image.stat()
        fingerprint.update(
            f"{image.name}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode()
        )
    return cases, fingerprint.hexdigest()


def read_journal(path: Path) -> tuple[dict | None, set[str]]:
    if not path.exists():
        return None, set()
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        # A power loss may leave only the final JSONL record incomplete.
        last_newline = data.rfind(b"\n")
        valid_length = last_newline + 1
        with path.open("r+b") as handle:
            handle.truncate(valid_length)
            handle.flush()
            os.fsync(handle.fileno())
        data = data[:valid_length]

    entries = []
    for line_number, line in enumerate(data.splitlines(), start=1):
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid journal JSON on line {line_number} in {path}"
            ) from exc
    if not entries or entries[0].get("event") != "run":
        raise ValueError(f"Not a recognized run journal: {path}")
    done = {
        entry["stem"] for entry in entries
        if entry.get("event") == "case_done" and isinstance(entry.get("stem"), str)
    }
    return entries[0], done


def append_journal(path: Path, entry: dict) -> None:
    encoded = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def next_record_index() -> int:
    report_dir = ROOT_DIR / "report"
    indices = [23]
    for path in report_dir.glob("round_*.md"):
        match = ROUND_PATTERN.match(path.name)
        if match:
            indices.append(int(match.group(1)))
    audit_path = report_dir / "audit.jsonl"
    if audit_path.is_file():
        with audit_path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    value = json.loads(line).get("record_index")
                    if isinstance(value, int):
                        indices.append(value)
                except json.JSONDecodeError:
                    continue
    return max(indices) + 1


def available_counts(cases: list[dict[str, str]]) -> dict[str, int]:
    return {
        code: sum(case["truth"] == class_name for case in cases)
        for code, class_name in DX_TO_CLASS.items()
    }


def parse_quotas(values: list[str] | None) -> dict[str, int] | None:
    if values is None:
        return None
    quotas: dict[str, int] = {}
    for value in values:
        code, separator, raw_count = value.partition("=")
        code = code.strip().upper()
        if not separator or code not in DX_TO_CLASS or code in quotas:
            raise ValueError(
                f"Invalid or duplicate quota {value!r}; use each known CLASS=COUNT once."
            )
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise ValueError(f"Quota must be an integer: {value!r}") from exc
        if count < 0:
            raise ValueError(f"Quota cannot be negative: {value!r}")
        quotas[code] = count
    if set(quotas) != set(DX_TO_CLASS):
        raise ValueError(
            "Exact selection requires one --quota for each of: "
            + ", ".join(DX_TO_CLASS)
        )
    return quotas


def balanced_quotas(total: int, rng: random.Random) -> dict[str, int]:
    """Split `total` across the eight classes as evenly as possible.

    The remainder is assigned to a seeded random subset of classes, so a
    balanced run is reproducible from its seed instead of always
    over-sampling the first codes in `DX_TO_CLASS` order.
    """
    codes = list(DX_TO_CLASS)
    base, extra = divmod(total, len(codes))
    order = list(codes)
    rng.shuffle(order)
    promoted = set(order[:extra])
    return {code: base + (1 if code in promoted else 0) for code in codes}


def choose_cases(
    cases: list[dict[str, str]],
    requested_mode: str | None = None,
    requested_quotas: dict[str, int] | None = None,
    requested_seed: int | None = None,
    requested_total: int | None = None,
) -> tuple[list[dict[str, str]], dict]:
    if requested_total is not None:
        if requested_quotas is not None:
            raise ValueError("--balanced and --quota are mutually exclusive.")
        if requested_mode not in (None, "exact"):
            raise ValueError("--balanced requires --selection exact.")
        if requested_total < 1:
            raise ValueError("--balanced must be greater than zero.")
        requested_mode = "exact"
    if requested_mode is None and not sys.stdin.isatty():
        raise RuntimeError(
            "A new run needs interactive selection. Start it from a terminal."
        )

    counts = available_counts(cases)
    unknown_count = sum(case["truth"] == "UNK" for case in cases)
    mode = requested_mode
    if mode is None:
        print(
            "Choose run mode: [r] random (all images, including UNK), "
            "[e] exact (quotas for 8 labelled classes; UNK excluded)"
        )
        while True:
            answer = input("Mode [r/e]: ").strip().lower()
            if answer in {"r", "random"}:
                mode = "random"
                break
            if answer in {"e", "exact"}:
                mode = "exact"
                break
            print("Please enter r for random or e for exact.")

    if mode == "random" and requested_quotas is not None:
        raise ValueError("--quota can only be used with --selection exact.")
    seed = requested_seed if requested_seed is not None else secrets.randbits(63)
    rng = random.Random(seed)
    if mode == "random":
        selected = list(cases)
        rng.shuffle(selected)
        selection = {
            "selection_mode": mode,
            "seed": seed,
            "quotas": None,
        }
        print(
            f"Random order created: {len(selected)} images "
            f"(including {unknown_count} UNK samples). seed={seed}"
        )
        return selected, selection

    quotas = requested_quotas
    if requested_total is not None:
        quotas = balanced_quotas(requested_total, rng)
        print(
            f"Balanced subset requested: {requested_total} images across "
            f"{len(DX_TO_CLASS)} classes; quotas: {quotas}"
        )
    elif quotas is None:
        if not sys.stdin.isatty():
            raise RuntimeError("Exact selection needs the eight class quotas.")
        print("Enter the exact count for each class; zero is allowed.")
        quotas = {}
        for code, class_name in DX_TO_CLASS.items():
            available = counts[code]
            while True:
                raw = input(
                    f"{code} / {class_name} (available: {available}): "
                ).strip()
                try:
                    count = int(raw)
                except ValueError:
                    print("Count must be a non-negative integer.")
                    continue
                if count < 0 or count > available:
                    print(f"Value must be between 0 and {available}.")
                    continue
                quotas[code] = count
                break
    if set(quotas) != set(DX_TO_CLASS):
        raise ValueError("Exact selection requires quotas for all eight classes.")
    for code, count in quotas.items():
        if count > counts[code]:
            raise ValueError(
                f"Quota for {code} is {count}, but only {counts[code]} are available."
            )

    if not any(quotas.values()):
        raise ValueError("Total quota cannot be zero.")

    buckets: dict[str, list[dict[str, str]]] = {}
    for code, class_name in DX_TO_CLASS.items():
        pool = [case for case in cases if case["truth"] == class_name]
        buckets[code] = rng.sample(pool, quotas[code])

    # Mix classes throughout the run while keeping each class's selected
    # examples in a random order. This improves the class balance of prefixes.
    selected = []
    while any(buckets.values()):
        cycle = [code for code in DX_TO_CLASS if buckets[code]]
        rng.shuffle(cycle)
        for code in cycle:
            selected.append(buckets[code].pop())

    selection = {
        "selection_mode": mode,
        "seed": seed,
        "quotas": quotas,
    }
    print(f"Subset total: {len(selected)} images; quotas: {quotas}")
    print(
        f"Exact subset created: {len(selected)} images; "
        f"UNK samples ({unknown_count}) are not included in this mode. "
        f"seed={seed}"
    )
    return selected, selection


def load_saved_selection(
    header: dict, cases: list[dict[str, str]]
) -> tuple[list[dict[str, str]], dict]:
    by_stem = {case["stem"]: case for case in cases}
    stems = header.get("selected_stems")
    if (
        not isinstance(stems, list)
        or not stems
        or any(not isinstance(stem, str) or stem not in by_stem for stem in stems)
        or len(stems) != len(set(stems))
    ):
        raise ValueError("The saved journal has an invalid selected_stems list.")
    selection = {
        "selection_mode": header.get("selection_mode"),
        "seed": header.get("seed"),
        "quotas": header.get("quotas"),
    }
    if selection["selection_mode"] == "random":
        if selection["quotas"] is not None or set(stems) != set(by_stem):
            raise ValueError("The saved random selection is incomplete.")
    elif selection["selection_mode"] == "exact":
        quotas = selection["quotas"]
        if (
            not isinstance(quotas, dict)
            or set(quotas) != set(DX_TO_CLASS)
            or any(not isinstance(value, int) or value < 0
                   for value in quotas.values())
        ):
            raise ValueError("The saved exact quotas are invalid.")
        expected = {
            class_name: quotas[code]
            for code, class_name in DX_TO_CLASS.items()
        }
        actual = {
            class_name: sum(case["truth"] == class_name for case in (
                by_stem[stem] for stem in stems
            ))
            for class_name in DX_TO_CLASS.values()
        }
        if actual != expected:
            raise ValueError("The saved selection does not match its quotas.")
    else:
        raise ValueError("The saved journal has an invalid selection mode.")
    return [by_stem[stem] for stem in stems], selection


def make_prompt_file(
    record_base: int,
    cases: list[dict[str, str]],
    state_path: Path,
) -> Path:
    demo_records = yaml.safe_load(DEMO_PROMPT.read_text(encoding="utf-8"))
    if not isinstance(demo_records, list) or not demo_records:
        raise ValueError(f"Expected prompt records in {DEMO_PROMPT}")

    records = [
        demo_records[index % len(demo_records)]
        for index in range(record_base)
    ]
    # Ground-truth labels are deliberately excluded from records sent to agents.
    records.extend({"image_path": case["image_path"]} for case in cases)
    prompt_path = state_path.with_name(f"{state_path.stem}_prompt.yaml")
    contents = yaml.safe_dump(
        records, allow_unicode=True, sort_keys=False, width=100
    )
    selected_records = [{"image_path": case["image_path"]} for case in cases]
    if prompt_path.exists():
        existing_text = prompt_path.read_text(encoding="utf-8")
        if existing_text == contents:
            return prompt_path
        # A stale prompt file from an earlier run (e.g. one with a smaller
        # record_base) may still describe the same selected cases, only with
        # different demo-record padding. Regenerating it is safe in that case;
        # a differing selection is not, and must be resolved by the user.
        try:
            existing_records = yaml.safe_load(existing_text)
        except yaml.YAMLError:
            existing_records = None
        tail_matches = (
            len(selected_records) > 0
            and isinstance(existing_records, list)
            and len(existing_records) >= len(selected_records)
            and existing_records[-len(selected_records):] == selected_records
        )
        if not tail_matches:
            raise FileExistsError(
                f"Generated prompt file already exists with different contents: "
                f"{prompt_path}"
            )
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(prompt_path, contents)
    return prompt_path


def confusion_summary(state_path: Path) -> dict:
    header, _ = read_journal(state_path)
    if header is None:
        raise ValueError(f"No run journal found at {state_path}")
    entries = [
        json.loads(line)
        for line in state_path.read_text(encoding="utf-8").splitlines()
    ]
    results = {
        entry["stem"]: entry
        for entry in entries
        if entry.get("event") == "case_done"
    }

    class_names = list(DX_TO_CLASS.values())
    class_outputs = [*class_names, "suspicious", "inconclusive"]
    class_matrix = {
        truth: {prediction: 0 for prediction in class_outputs}
        for truth in class_names
    }
    # Grouped by the referee's malignant set (melanoma, SCC, BCC), not the
    # old MEL/SCC pair: a BCC that came out benign is exactly the miss this
    # table exists to expose.
    from control.triage import MALIGNANT_CLASSES

    triage_rows = {"malignant (MEL/SCC/BCC)": {}, "Other 5 classes": {}}
    triage_columns = ("suspicious", "benign", "inconclusive")
    for row in triage_rows.values():
        row.update({prediction: 0 for prediction in triage_columns})

    unk_count = 0
    case_details: list[dict[str, object]] = []
    for entry in results.values():
        truth = entry.get("truth")
        classes = entry_classes(entry)
        if truth == "UNK":
            unk_count += 1
            case_details.append({
                "stem": entry.get("stem"),
                "truth": truth,
                "decision": entry.get("decision"),
                "report": entry.get("report"),
                "tool_votes": entry.get("tool_votes", []),
                **classes,
            })
            continue
        if truth not in class_names:
            raise ValueError(f"Unknown ground-truth class in journal: {truth!r}")

        decision = entry.get("decision")
        predicted_class = classes["predicted_class"]
        if decision == "benign":
            if predicted_class not in class_names:
                raise ValueError(
                    f"Missing/invalid final class for benign case "
                    f"{entry.get('stem')}"
                )
            final_output = predicted_class
        elif decision in {"suspicious", "inconclusive"}:
            final_output = decision
        else:
            raise ValueError(
                f"Invalid referee decision for {entry.get('stem')}: {decision!r}"
            )

        class_matrix[truth][final_output] += 1
        actual_group = ("malignant (MEL/SCC/BCC)" if truth in MALIGNANT_CLASSES
                        else "Other 5 classes")
        triage_rows[actual_group][decision] += 1
        case_details.append({
            "stem": entry.get("stem"),
            "truth": truth,
            "decision": decision,
            "predicted_class": predicted_class,
            "likely_class": classes["likely_class"],
            "likely_confidence": classes["likely_confidence"],
            "report": entry.get("report"),
            "tool_votes": entry.get("tool_votes", []),
        })
    selected_total = header.get("selected_total", len(results))
    return {
        "selection_mode": header.get("selection_mode"),
        "selected_total": selected_total,
        "completed_total": len(results),
        "remaining": max(0, selected_total - len(results)),
        "unk_excluded_from_matrices": unk_count,
        "case_details": case_details,
        "triage_matrix": {
            "rows": list(triage_rows),
            "columns": list(triage_columns),
            "counts": triage_rows,
        },
        "class_output_matrix": {
            "rows": class_names,
            "columns": class_outputs,
            "counts": class_matrix,
        },
    }


def _atomic_write(path: Path, contents: str) -> None:
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(contents)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def write_confusion_outputs(state_path: Path) -> tuple[Path, Path, Path, Path]:
    summary = confusion_summary(state_path)
    json_path = state_path.with_name(f"{state_path.stem}_confusion.json")
    triage_csv = state_path.with_name(f"{state_path.stem}_triage_confusion.csv")
    class_csv = state_path.with_name(f"{state_path.stem}_class_confusion.csv")
    details_csv = state_path.with_name(f"{state_path.stem}_case_details.csv")
    _atomic_write(
        json_path,
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )

    import io

    for path, matrix_key in (
        (triage_csv, "triage_matrix"),
        (class_csv, "class_output_matrix"),
    ):
        matrix = summary[matrix_key]
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["Actual \\ Predicted", *matrix["columns"]])
        for truth in matrix["rows"]:
            writer.writerow(
                [truth, *(matrix["counts"][truth][name]
                          for name in matrix["columns"])]
            )
        _atomic_write(path, buffer.getvalue())

    details_buffer = io.StringIO(newline="")
    details_writer = csv.writer(details_buffer)
    details_writer.writerow(
        ["Case", "Ground truth", "Decision", "Predicted class",
         "Likely class", "Likely confidence", "Tool votes"]
    )
    for detail in summary.get("case_details", []):
        votes = "; ".join(
            f"{vote.get('tool')}: {vote.get('predicted_class')} "
            f"({vote.get('confidence')})"
            for vote in detail.get("tool_votes", [])
        )
        details_writer.writerow([
            detail.get("stem"),
            detail.get("truth"),
            detail.get("decision"),
            detail.get("predicted_class"),
            detail.get("likely_class"),
            detail.get("likely_confidence"),
            votes,
        ])
    _atomic_write(details_csv, details_buffer.getvalue())
    return json_path, triage_csv, class_csv, details_csv


def stage_report(case: dict, record_index: int):
    def report(stage: str, payload: dict) -> None:
        detail = ""
        if stage == "brain":
            detail = f" session={payload.get('session')}"
        print(
            f"[{case['stem']} index={record_index}] stage={stage}{detail}",
            flush=True,
        )
    return report


def parse_tool_votes(report_text: str) -> list[dict[str, object]]:
    votes: list[dict[str, object]] = []
    for line in report_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        parts = [part.strip() for part in stripped.strip("|").split("|")]
        if len(parts) < 9:
            continue
        if parts[0] == "#" or parts[1].lower() == "tool":
            continue
        try:
            int(parts[0])
        except ValueError:
            continue
        tool = parts[1]
        predicted_class = parts[2] if parts[2] and parts[2] != "—" else None
        try:
            confidence = float(parts[3]) if parts[3] and parts[3] != "—" else None
        except ValueError:
            confidence = None
        tool_flags = [flag for flag in parts[6].split(",") if flag and flag != "none"]
        agent_flags = [flag for flag in parts[7].split(",") if flag and flag != "none"]
        votes.append({
            "tool": tool,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "tool_uncertainty_flags": tool_flags,
            "agent_uncertainty_flags": agent_flags,
        })
    return votes


DECISION_RE = re.compile(
    r"^- Decision: \*\*.+?\*\* — (?P<reason>.*)$", re.MULTILINE)
NAMED_CLASS_RES = (
    re.compile(r"^weighted majority: (?P<cls>.+?) \("),
    re.compile(r"^borderline verdict \((?P<cls>.+?), "),
    re.compile(r"^malignancy vote \((?P<cls>.+?), "),
)
LIKELY_RE = re.compile(
    r"^- Likely class \(advisory\): (?P<cls>.+?) "
    r"\(confidence (?P<conf>.+?)\)$", re.MULTILINE)


def _known_classes() -> set[str]:
    return set(DX_TO_CLASS.values())


def _tally_fields(votes: list[dict[str, object]]
                  ) -> tuple[str | None, float | None]:
    """Referee tally over distinct countable rows: (class, confidence).

    Mirrors control.decide: one vote per TOOL (the tool's best countable
    verdict counts once) and the class confidence is the highest confidence
    among that class's unique verdicts. Countable means a known class AND a
    confidence — a row with `None` confidence never voted.
    """
    best: dict[str, tuple[str, float]] = {}
    for vote in votes:
        cls = vote.get("predicted_class")
        tool = str(vote.get("tool") or "")
        confidence = vote.get("confidence")
        if not tool or cls not in _known_classes() or confidence is None:
            continue
        value = float(confidence)
        if tool not in best or value > best[tool][1]:
            best[tool] = (str(cls), value)
    if not best:
        return None, None
    tally: dict[str, int] = {}
    for cls, _ in best.values():
        tally[cls] = tally.get(cls, 0) + 1
    winner = max(
        tally,
        key=lambda name: (tally[name], max(
            conf for cls, conf in best.values() if cls == name)),
    )
    confidence = max(conf for cls, conf in best.values() if cls == winner)
    return winner, confidence


def parse_reported_classes(report_text: str,
                           votes: list[dict[str, object]] | None = None
                           ) -> dict[str, object]:
    """Class fields for the case-details CSV from one round report.

    `predicted_class` is the class the referee's fired rule named. A
    suspicious or inconclusive round has no benign majority, so it falls
    back to the advisory tally winner and then to the most-voted class in
    the receipt table. The old parser only recognised the benign-majority
    wording, which is why every suspicious row wrote an empty column.
    """
    likely_class = None
    likely_confidence = None
    likely = LIKELY_RE.search(report_text)
    if likely:
        likely_class = likely.group("cls").strip()
        try:
            likely_confidence = float(likely.group("conf"))
        except (TypeError, ValueError):
            likely_confidence = None

    predicted_class = None
    decision = DECISION_RE.search(report_text)
    if decision:
        reason = decision.group("reason").strip()
        for rule in NAMED_CLASS_RES:
            named = rule.match(reason)
            if named:
                predicted_class = named.group("cls").strip()
                break
    rows = votes if votes is not None else parse_tool_votes(report_text)
    tally_class, tally_confidence = _tally_fields(rows)
    if likely_class is None:
        # Old reports predate the advisory line; the tally is the same
        # computation the referee performs, so nothing is invented.
        likely_class = tally_class
        likely_confidence = tally_confidence
    if predicted_class is None:
        predicted_class = tally_class or likely_class
    return {
        "predicted_class": predicted_class,
        "likely_class": likely_class,
        "likely_confidence": likely_confidence,
    }


def entry_classes(entry: dict) -> dict[str, object]:
    """Journal class fields, backfilled from the stored report.

    The journal is append-only, so rows written before a parser fix keep
    their nulls. The report is the authoritative artifact and carries the
    same evidence (decision line, advisory class, receipt table), so a
    summary over an old journal self-heals instead of writing blanks.
    """
    keys = ("predicted_class", "likely_class", "likely_confidence")
    values = {key: entry.get(key) for key in keys}
    if values["predicted_class"] is not None and values["likely_class"] is not None:
        return values
    path = entry.get("report")
    if not path:
        return values
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return values
    parsed = parse_reported_classes(text)
    return {key: values[key] if values[key] is not None else parsed[key]
            for key in keys}


def blur_variance(image_path) -> float:
    try:
        from tools.runtime import ensure_runtime

        ensure_runtime(("cv2", "numpy"))
        import cv2
    except Exception:
        return 0.0
    image = cv2.imread(str(image_path))
    if image is None:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> int:
    args = parse_args()
    cases, fingerprint = discover_cases()
    if args.min_blur is not None:
        cases = [
            case for case in cases
            if blur_variance(ROOT_DIR / case["image_path"]) >= args.min_blur
        ]
        if not cases:
            raise SystemExit("No images satisfy the requested blur threshold.")
    state_path = args.state.expanduser()
    if not state_path.is_absolute():
        state_path = ROOT_DIR / state_path

    header, completed = read_journal(state_path)
    config = {
        "dataset_fingerprint": fingerprint,
        "dataset_total": len(cases),
        "agent_id": args.agent_id,
        "agent_model": args.agent_model,
        "strict_models": args.strict_models,
        "min_blur": args.min_blur,
    }
    if header is not None:
        for key, value in config.items():
            if header.get(key) != value:
                raise ValueError(
                    f"Journal does not match current {key}: "
                    f"stored={header.get(key)!r}, current={value!r}. "
                    "Use a different --state file for a separate run."
                )
        if args.selection and header.get("selection_mode") != args.selection:
            raise ValueError("The selection mode differs from the saved run.")
        if args.quotas is not None and header.get("quotas") != args.quotas:
            raise ValueError("The class quotas differ from the saved run.")
        if args.seed is not None and header.get("seed") != args.seed:
            raise ValueError("The random seed differs from the saved run.")
        record_base = header.get("record_base")
        if not isinstance(record_base, int) or record_base < 0:
            raise ValueError(f"Invalid record_base in journal: {state_path}")
        selected, selection = load_saved_selection(header, cases)
        if not completed.issubset({case["stem"] for case in selected}):
            raise ValueError("The journal contains completed cases outside its selection.")
    elif args.plan and args.selection is None and args.balanced is None:
        counts = available_counts(cases)
        print(
            f"Dataset: {len(cases)} images; "
            f"8-class labelled: {sum(counts.values())}; "
            f"UNK: {len(cases) - sum(counts.values())}"
        )
        for code, class_name in DX_TO_CLASS.items():
            print(f"  {code} ({class_name}): {counts[code]}")
        print(f"Journal: {state_path} (plan mode does not create it)")
        return 0
    else:
        selected, selection = choose_cases(
            cases,
            requested_mode=args.selection,
            requested_quotas=args.quotas,
            requested_seed=args.seed,
            requested_total=args.balanced,
        )
        if args.plan:
            print(f"Selection: {selection['selection_mode']} "
                  f"({len(selected)} cases); quotas: {selection['quotas']}")
            print(f"Journal: {state_path} (plan mode does not create it)")
            return 0
        record_base = next_record_index()
        header = {
            "event": "run",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "record_base": record_base,
            "selected_total": len(selected),
            "selected_stems": [case["stem"] for case in selected],
            **selection,
            **config,
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        append_journal(state_path, header)

    pending = [case for case in selected if case["stem"] not in completed]
    if args.plan:
        print(
            f"Selection: {selection['selection_mode']} "
            f"({len(selected)} cases); completed: {len(completed)}; "
            f"remaining: {len(pending)}; record index base: {record_base}"
        )
        print(f"Saved quotas: {selection['quotas']}")
        print(f"Journal: {state_path} (plan mode does not create it)")
        return 0

    if args.limit is not None:
        pending = pending[:args.limit]
    if not pending:
        # A completed journal is resumed, never re-run: a silent zero-case
        # invocation looks exactly like a finished sweep and quietly reports
        # results computed by older code, so say so out loud.
        print(
            f"Nothing to run: all {len(completed)}/{len(selected)} selected "
            f"cases are already completed in {state_path}. A completed "
            f"journal is resumed, never re-run, so code changes made since "
            f"then are not reflected; archive the journal or pass "
            f"--state <new path> to start a fresh run. The summary below "
            f"re-uses the stored results.",
            flush=True,
        )
    prompt_path = make_prompt_file(record_base, selected, state_path)
    print(
        f"Selection: {selection['selection_mode']} ({len(selected)} cases); "
        f"starting {len(pending)} not-yet-completed case(s). "
        f"Journal: {state_path}",
        flush=True,
    )

    if args.agent_model:
        os.environ["SKIN_AGENT_MODEL"] = args.agent_model
    from orchestrator import run_round

    failures = 0
    case_indices = {case["stem"]: index for index, case in enumerate(selected)}
    completed_at_start = len(completed)
    for attempt_number, case in enumerate(pending, start=1):
        record_index = record_base + case_indices[case["stem"]]
        append_journal(state_path, {
            "event": "case_started",
            "stem": case["stem"],
            "record_index": record_index,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        print(
            f"[{completed_at_start + attempt_number}/{len(selected)}] "
            f"Starting {case['stem']}",
            flush=True,
        )
        try:
            report_path = run_round(
                record_index,
                prompt_file=str(prompt_path),
                agent_id=args.agent_id,
                strict_models=args.strict_models,
                on_stage=stage_report(case, record_index),
            )
            report_text = report_path.read_text(encoding="utf-8")
            decision_match = re.search(
                r"^- Decision: \*\*(benign|suspicious|inconclusive)\*\* — (.*)$",
                report_text,
                flags=re.MULTILINE,
            )
            if decision_match is None:
                raise ValueError(
                    f"Could not read referee decision from {report_path}"
                )
            decision = decision_match.group(1)
            tool_votes = parse_tool_votes(report_text)
            reported = parse_reported_classes(report_text, tool_votes)
            predicted_class = reported["predicted_class"]
            if decision == "benign" and predicted_class is None:
                raise ValueError(
                    f"Could not read final class from {report_path}"
                )
            likely_class = reported["likely_class"]
            likely_confidence = reported["likely_confidence"]
        except KeyboardInterrupt:
            print(
                "\nInterrupted. Completed cases are saved; rerun this command "
                "to resume.",
                flush=True,
            )
            outputs = write_confusion_outputs(state_path)
            print(f"Partial confusion matrices saved: {outputs[0]}", flush=True)
            return 130
        except Exception as exc:
            failures += 1
            append_journal(state_path, {
                "event": "case_failed",
                "stem": case["stem"],
                "record_index": record_index,
                "failed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(
                f"FAILED {case['stem']}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            continue

        append_journal(state_path, {
            "event": "case_done",
            "stem": case["stem"],
            "truth": case["truth"],
            "record_index": record_index,
            "decision": decision,
            "predicted_class": predicted_class,
            "likely_class": likely_class,
            "likely_confidence": likely_confidence,
            "report": str(report_path),
            "tool_votes": tool_votes,
            "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        completed.add(case["stem"])
        print(
            f"Completed {len(completed)}/{len(selected)}: {case['stem']} "
            f"-> {report_path}",
            flush=True,
        )

    remaining = len(selected) - len(completed)
    print(
        f"Finished this invocation: completed={len(completed)}/{len(selected)}, "
        f"remaining={remaining}, failures_this_run={failures}.",
        flush=True,
    )
    if remaining:
        print("Rerun the same command to retry failed or unfinished cases.")
    outputs = write_confusion_outputs(state_path)
    print(f"Confusion matrices saved: {outputs[0]}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
