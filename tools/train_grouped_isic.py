"""Reproducible lesion-grouped training for ConvNeXt ISIC2019 models.

Stages:
  1. Run 5-fold grouped cross-validation over the ISIC2019 fit pool.
  2. Train final ConvNeXt-Tiny and ConvNeXt-Small checkpoints.
  3. Fit sensitivity calibration on the disjoint calibration split.
  4. Run held-out calibration and the official ISIC2019 test evaluation.

Usage:
  .venv/bin/python tools/train_grouped_isic.py
  .venv/bin/python tools/train_grouped_isic.py --arch convnext_tiny --skip-cv
  .venv/bin/python tools/train_grouped_isic.py --arch convnext_small --skip-cv
  .venv/bin/python tools/train_grouped_isic.py --dry-run
  .venv/bin/python tools/train_grouped_isic.py --skip-cv --epochs 10
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.eval import grouped_cv_splits, split_for_training  # noqa: E402


ARCH_CONFIG = {
    "convnext_tiny": {
        "dir": "isic-convnext-tiny",
        "lr": 2e-4,
        "batch_size": 32,
    },
    "convnext_small": {
        "dir": "isic-convnext-small",
        "lr": 1.5e-4,
        "batch_size": 16,
    },
}

NUMBERED_TOOLS = {
    "one": "skin-lesion-mid",
    "two": "skin-lesion-high",
    "three": "ham10000-cnn",
    "four": "drdiag-vlm",
    "five": "multimodal-fusion",
    "six": "dermai-b0",
    "seven": "vlm-ollama",
    "eight": "ensemble-high",
    "nine": "isic-efficientnet-b4",
    "ten": "isic-resnet50",
    "eleven": "isic-vit",
    "twelve": "isic-convnext-tiny",
    "thirteen": "isic-convnext-small",
}


def python_command(*args: object) -> list[str]:
    return [
        str(BASE_DIR / ".venv" / "bin" / "python"),
        *[str(arg) for arg in args],
    ]


def run(command: list[str], dry_run: bool) -> None:
    print("+", " ".join(str(arg) for arg in command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=BASE_DIR, check=True)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def train_command(
    arch: str,
    split_json: Path,
    out_dir: Path,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
) -> list[str]:
    return python_command(
        "tools/train_isic.py",
        "--arch",
        arch,
        "--epochs",
        epochs,
        "--size",
        288,
        "--lr",
        lr,
        "--melanoma-weight",
        2.0,
        "--scc-weight",
        1.0,
        "--batch-size",
        batch_size,
        "--seed",
        seed,
        "--split-json",
        split_json,
        "--out",
        out_dir,
    )


def run_calibration_chain(tool_name: str, model_dir: str,
                          args: argparse.Namespace) -> None:
    """fit_temperature -> calibrate -> official-test eval for one model."""
    run(
        python_command("tools/fit_temperature.py", "--model-dir", model_dir),
        args.dry_run,
    )
    run(
        python_command(
            "tools/calibrate.py",
            "--tools",
            tool_name,
            "--split",
            "heldout",
            "--per-class",
            30,
            "--json-dir",
            "calibration",
            "--jobs",
            args.calib_jobs,
            "--report",
            f"calibration/{tool_name}.md",
        ),
        args.dry_run,
    )
    run(
        python_command(
            "tools/eval_external.py",
            "--model-dir",
            model_dir,
            "--out",
            f"report/{tool_name}_test_eval.md",
        ),
        args.dry_run,
    )


def run_isic_model(
    arch: str,
    model_dir: str,
    tool_name: str,
    args: argparse.Namespace,
) -> int:
    # (size, lr, batch, epochs, dir). The epochs/size are the ones whose
    # meta.json history produced the passing checkpoints in tools/
    # WEIGHTS.md; the old 4-epoch/224px settings retrained over a 10-12
    # epoch/288px checkpoint and made it worse, because four OneCycle
    # epochs never leave the warm-up. The learning rates are unchanged
    # from the runs that produced those checkpoints.
    size, lr, batch_size, epochs, default_dir = {
        "efficientnet_b0": (224, 1e-4, 64, 12, "dermai-b0-8class"),
        "efficientnet_b4": (288, 1e-4, 32, 10, "isic-efficientnet-b4"),
        "resnet50": (288, 1e-4, 32, 12, "isic-resnet50"),
        "vit_b_16": (224, 1e-4, 24, 12, "isic-vit-b16"),
    }[arch]
    if model_dir:
        default_dir = model_dir
    if not args.skip_train:
        run(
            python_command(
                "tools/train_isic.py",
                "--arch",
                arch,
                "--epochs",
                epochs,
                "--size",
                size,
                "--lr",
                lr,
                "--melanoma-weight",
                2.0,
                "--scc-weight",
                1.5,
                "--batch-size",
                batch_size,
                "--seed",
                args.seed,
                "--workers",
                args.workers,
                "--out",
                BASE_DIR / "models" / default_dir,
            ),
            args.dry_run,
        )
    run_calibration_chain(tool_name, f"models/{default_dir}", args)
    return 0


def run_numbered_tool(tool_name: str, args: argparse.Namespace) -> int:
    print(f"Selected tool: {tool_name}", flush=True)

    if tool_name in ("skin-lesion-mid", "dermai-b0"):
        return run_isic_model(
            "efficientnet_b0",
            "dermai-b0-8class",
            tool_name,
            args,
        )
    if tool_name == "ham10000-cnn":
        if not args.skip_train:
            run(python_command(
                "tools/train_extra.py",
                "--target",
                "fast",
                "--epochs",
                15,
                "--seed",
                args.seed,
                "--workers",
                args.workers,
            ), args.dry_run)
        run(python_command(
            "tools/fit_temperature.py",
            "--model-dir",
            "models/derm-cnn-8class",
        ), args.dry_run)
    elif tool_name == "multimodal-fusion":
        if not args.skip_train:
            run(python_command(
                "tools/train_extra.py",
                "--target",
                "multimodal",
                "--epochs",
                30,
                "--seed",
                args.seed,
                "--workers",
                args.workers,
            ), args.dry_run)
        run(python_command(
            "tools/fit_temperature.py",
            "--model-dir",
            "models/multimodal-8class",
        ), args.dry_run)
    elif tool_name in ("ensemble-high", "skin-lesion-high"):
        if not args.skip_train:
            run(python_command(
                "tools/train_extra.py",
                "--target",
                "fast",
                "--epochs",
                15,
                "--seed",
                args.seed,
                "--workers",
                args.workers,
            ), args.dry_run)
            run(python_command(
                "tools/train_extra.py",
                "--target",
                "multimodal",
                "--epochs",
                30,
                "--seed",
                args.seed,
                "--workers",
                args.workers,
            ), args.dry_run)
        run(python_command(
            "tools/fit_temperature.py",
            "--model-dir",
            "models/ensemble-high",
        ), args.dry_run)
        run(python_command(
            "tools/eval_external.py",
            "--ensemble",
            "--out",
            f"report/{tool_name}_test_eval.md",
        ), args.dry_run)
        # This branch used to return before calibrate.py ran, so
        # calibration/<tool>.json (the gate record) was never refreshed
        # for the ensemble tools.
        run(python_command(
            "tools/calibrate.py",
            "--tools",
            tool_name,
            "--split",
            "heldout",
            "--per-class",
            30,
            "--json-dir",
            "calibration",
            "--jobs",
            args.calib_jobs,
            "--report",
            f"calibration/{tool_name}.md",
        ), args.dry_run)
        return 0
    elif tool_name == "isic-efficientnet-b4":
        return run_isic_model(
            "efficientnet_b4",
            "isic-efficientnet-b4",
            tool_name,
            args,
        )
    elif tool_name == "isic-resnet50":
        return run_isic_model(
            "resnet50",
            "isic-resnet50",
            tool_name,
            args,
        )
    elif tool_name == "isic-vit":
        return run_isic_model(
            "vit_b_16",
            "isic-vit-b16",
            tool_name,
            args,
        )
    elif tool_name in ("isic-convnext-tiny", "isic-convnext-small"):
        arch = ("convnext_tiny" if tool_name == "isic-convnext-tiny"
                else "convnext_small")
        if not args.skip_train:
            run(python_command(
                "tools/train_grouped_isic.py",
                "--arch",
                arch,
                "--skip-cv",
            ), args.dry_run)
            return 0
        run_calibration_chain(
            tool_name, f"models/{ARCH_CONFIG[arch]['dir']}", args)
        return 0
    elif tool_name == "drdiag-vlm":
        print(
            "drdiag-vlm uses a pretrained/fine-tuned external Qwen2-VL "
            "checkpoint and has no in-repository ISIC2019 training command.",
            flush=True,
        )
        run(["ollama", "list"], args.dry_run)
        return 1 if not args.dry_run else 0
    elif tool_name == "vlm-ollama":
        run(["ollama", "pull", "qwen3-vl:8b"], args.dry_run)
        run(["ollama", "list"], args.dry_run)
        return 0

    run(
        python_command(
            "tools/calibrate.py",
            "--tools",
            tool_name,
            "--split",
            "heldout",
            "--per-class",
            30,
            "--json-dir",
            "calibration",
            "--jobs",
            args.calib_jobs,
            "--report",
            f"calibration/{tool_name}.md",
        ),
        args.dry_run,
    )
    model_dir = {
        "ham10000-cnn": "models/derm-cnn-8class",
        "multimodal-fusion": "models/multimodal-8class",
        "ensemble-high": "models/multimodal-8class",
        "skin-lesion-high": "models/multimodal-8class",
    }.get(tool_name)
    if model_dir:
        run(
            python_command(
                "tools/eval_external.py",
                "--model-dir",
                model_dir,
                "--out",
                f"report/{tool_name}_test_eval.md",
            ),
            args.dry_run,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and validate ISIC2019 ConvNeXt models with lesion grouping.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--arch",
        choices=sorted(ARCH_CONFIG),
        default=None,
        help="Train one architecture only.",
    )
    parser.add_argument(
        "--arches",
        nargs="+",
        choices=sorted(ARCH_CONFIG),
        default=None,
        help="Deprecated compatibility option for selecting multiple architectures.",
    )
    for number in NUMBERED_TOOLS:
        parser.add_argument(
            f"--{number}",
            action="store_true",
            help=f"Train tool {number}: {NUMBERED_TOOLS[number]}",
        )
    parser.add_argument(
        "--tool",
        choices=sorted(set(NUMBERED_TOOLS.values())),
        default=None,
        help="Train one tool by manifest name.",
    )
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--skip-final", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Reuse the existing checkpoints; only refit calibration and "
             "re-run the official-test eval. Tools that share weights with "
             "another tool need this, not a second training pass.",
    )
    parser.add_argument(
        "--calib-jobs",
        type=int,
        default=2,
        help="Concurrent calibrate.py workers (each loads one model).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    numbered_selections = [
        NUMBERED_TOOLS[number]
        for number in NUMBERED_TOOLS
        if getattr(args, number)
    ]
    if args.tool:
        numbered_selections.append(args.tool)
    if args.arch and numbered_selections:
        parser.error("--arch cannot be combined with a numbered tool or --tool")
    if args.arches and numbered_selections:
        parser.error("--arches cannot be combined with a numbered tool or --tool")
    if len(numbered_selections) > 1:
        parser.error("Select exactly one numbered tool or --tool")
    if numbered_selections:
        selected_tool = numbered_selections[0]
        return run_numbered_tool(selected_tool, args)
    if args.arch and args.arches:
        parser.error("--arch and --arches cannot be used together")
    if args.arch:
        selected_arches = [args.arch]
    elif args.arches:
        selected_arches = list(args.arches)
    else:
        selected_arches = ["convnext_tiny", "convnext_small"]

    split_dir = BASE_DIR / "report" / "grouped_splits"
    cv_results: dict[str, list[dict[str, object]]] = {}

    if not args.skip_cv:
        folds = grouped_cv_splits(
            n_splits=args.cv_folds,
            seed=args.seed,
        )
        if len(folds) != args.cv_folds:
            raise RuntimeError(
                f"Expected {args.cv_folds} folds, generated {len(folds)}",
            )
        for arch in selected_arches:
            config = ARCH_CONFIG[arch]
            cv_results[arch] = []
            for fold_index, (train, val) in enumerate(folds, 1):
                split_file = split_dir / f"{arch}_cv{fold_index}.json"
                write_json(split_file, {
                    "train": train,
                    "calibration": [],
                    "val": val,
                    "heldout": [],
                })
                out_dir = BASE_DIR / "models" / (
                    f"{config['dir']}-cv{fold_index}"
                )
                command = train_command(
                    arch,
                    split_file,
                    out_dir,
                    args.epochs,
                    config["lr"],
                    config["batch_size"],
                    args.seed + fold_index,
                )
                command += ["--workers", args.workers]
                run(command, args.dry_run)
                if not args.dry_run:
                    meta = json.loads(
                        (out_dir / "meta.json").read_text(),
                    )
                    cv_results[arch].append({
                        "fold": fold_index,
                        "train_n": meta["train_n"],
                        "val_n": meta["val_n"],
                        "heldout_n": meta["heldout_n"],
                        "best_val_accuracy": meta["best_val_accuracy"],
                        "best_val_melanoma_recall":
                            meta["best_val_melanoma_recall"],
                        "best_val_scc_recall":
                            meta.get("best_val_scc_recall", 0.0),
                    })

        cv_report = {
            "seed": args.seed,
            "n_splits": args.cv_folds,
            "results": cv_results,
        }
        write_json(
            BASE_DIR / "report" / "grouped_cv_results.json",
            cv_report,
        )
        print(
            "Wrote",
            BASE_DIR / "report" / "grouped_cv_results.json",
            flush=True,
        )

    if not args.skip_final:
        train, calibration, val, heldout = split_for_training()
        final_split_file = split_dir / "final.json"
        write_json(final_split_file, {
            "train": train,
            "calibration": calibration,
            "val": val,
            "heldout": heldout,
        })
        for arch in selected_arches:
            config = ARCH_CONFIG[arch]
            out_dir = BASE_DIR / "models" / config["dir"]
            command = train_command(
                arch,
                final_split_file,
                out_dir,
                args.epochs,
                config["lr"],
                config["batch_size"],
                args.seed,
            )
            command += ["--workers", args.workers]
            run(command, args.dry_run)

            fit_command = python_command(
                "tools/fit_temperature.py",
                "--model-dir",
                f"models/{config['dir']}",
            )
            run(fit_command, args.dry_run)

            calibrate_command = python_command(
                "tools/calibrate.py",
                "--tools",
                f"isic-{arch.replace('_', '-')}",
                "--split",
                "heldout",
                "--per-class",
                30,
                "--json-dir",
                "calibration",
                "--report",
                "calibration/SUMMARY.md",
            )
            run(calibrate_command, args.dry_run)

    if not args.skip_eval:
        model_dirs = [
            f"models/{ARCH_CONFIG[arch]['dir']}"
            for arch in selected_arches
        ]
        suffix = (
            "convnext"
            if len(selected_arches) > 1
            else selected_arches[0].replace("_", "-")
        )
        eval_command = python_command(
            "tools/eval_external.py",
            "--model-dir",
            *model_dirs,
            "--out",
            f"report/isic2019_{suffix}_test_eval.md",
        )
        run(eval_command, args.dry_run)

    print("Training pipeline complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
