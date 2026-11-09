"""Fit sensitivity calibration for one fine-tuned ISIC2019 model.

Build script (not a manifest tool). Runs the deployed checkpoint on the
disjoint calibration split in one process, fits the smallest melanoma
logit bias that reaches the target melanoma recall, refits temperature by
NLL on the adjusted logits, and writes `models/<name>/calibration.json` —
the file `tools/isic_common.py` reads before serving a prediction.

The high-tier ensemble (models/ensemble-high) has no single checkpoint;
given a directory without best.pt whose name contains "ensemble" it
fits the averaged fast+fusion distribution instead.

Usage:
  .venv/bin/python tools/fit_temperature.py --model-dir models/isic-resnet50
  .venv/bin/python tools/fit_temperature.py --model-dir models/ensemble-high
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from control.calibration import (  # noqa: E402
    TARGET_MELANOMA_RECALL,
    fit_sensitive_calibration,
)
from control.eval import image_path_for_stem, split_for_training  # noqa: E402


def build_predictor(model_dir: Path, center_crop: bool = False):
    """Return predict(stem, image_path) for any 8-class checkpoint format.

    The ISIC fine-tunes, the compact fast CNN and the fusion model all
    store `arch` in best.pt; dispatch on it so one fitting routine serves
    every checkpoint that serves a diagnostic tool.
    """
    import torch

    checkpoint = torch.load(str(model_dir / "best.pt"), map_location="cpu",
                            weights_only=False)
    arch = str(checkpoint.get("arch", ""))
    del checkpoint

    if arch == "fast_cnn":
        from tools.fast_cnn_common import probabilities as fast_prob

        def predict(stem: str, image_path: str):
            return fast_prob(image_path, model_dir=model_dir,
                             temperature=1.0, melanoma_bias=0.0)
    elif arch in ("cross_attention_fusion", "convnext_meta_mlp"):
        from tools.multimodal_common import load_metadata
        from tools.multimodal_common import probabilities as mm_prob

        table = load_metadata()

        def predict(stem: str, image_path: str):
            return mm_prob(image_path, table.get(stem, {}),
                           model_dir=model_dir, temperature=1.0,
                           melanoma_bias=0.0)
    else:
        from tools.isic_common import probabilities as isic_prob

        def predict(stem: str, image_path: str):
            return isic_prob(model_dir, image_path, temperature=1.0,
                             melanoma_bias=0.0, center_crop=center_crop)
    return predict


def build_ensemble_predictor():
    """Raw averaged fast+fusion distribution for the high-tier ensemble."""
    from tools.ensemble_high import probabilities as ensemble_prob
    from tools.multimodal_common import load_metadata

    table = load_metadata()

    def predict(stem: str, image_path: str):
        return ensemble_prob(image_path, table.get(stem, {}),
                             temperature=1.0, melanoma_bias=0.0)
    return predict


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fit temperature scaling on the calibration split.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--per-class", type=int, default=30)
    parser.add_argument("--target-melanoma-recall", type=float,
                        default=TARGET_MELANOMA_RECALL)
    parser.add_argument("--crop-eval", action="store_true",
                        help="Fit against an undistorted center crop "
                             "instead of squashing to a square.")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    model_dir = (Path(args.model_dir) if Path(args.model_dir).is_absolute()
                 else BASE_DIR / args.model_dir)
    if not (model_dir / "best.pt").exists():
        if "ensemble" not in model_dir.name:
            raise SystemExit(f"No checkpoint at {model_dir / 'best.pt'}")
        # The ensemble has no single checkpoint: fit the averaged members.
        if args.crop_eval:
            raise SystemExit(
                "--crop-eval is not supported for the ensemble fit")
        model_dir.mkdir(parents=True, exist_ok=True)
        predict = build_ensemble_predictor()
    else:
        predict = build_predictor(model_dir, args.crop_eval)

    _, calibration, _, _ = split_for_training(
        heldout_per_class=max(args.per_class, 30),
        cal_per_class=args.per_class)
    probs_by_stem: dict[str, dict[str, float]] = {}
    for i, (stem, _) in enumerate(calibration, 1):
        image = image_path_for_stem(stem)
        if image is None:
            continue
        probs_by_stem[stem] = predict(stem, str(image))
        if i % 50 == 0:
            print(f"  {i}/{len(calibration)}", flush=True)

    fit = fit_sensitive_calibration(
        probs_by_stem, dict(calibration),
        target_recall=args.target_melanoma_recall)
    if not fit.get("ok"):
        raise SystemExit(f"Fit failed: {fit.get('reason')}")
    fit.update({"tool": model_dir.name, "split": "calibration",
                "per_class": args.per_class,
                "generated_at": datetime.now(timezone.utc).isoformat()})
    out = Path(args.out) if args.out else model_dir / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fit, indent=2))
    print(f"bias={fit['melanoma_logit_bias']} T={fit['temperature']} "
          f"MEL recall {fit['calibration_melanoma_recall']} "
          f"acc {fit['calibration_accuracy']} "
          f"NLL {fit['nll_before']} -> {fit['nll_after']} "
          f"(n={fit['n']}); wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
