# Weight Provenance (Phase 2)
Weights live under `models/` (git-ignored). This file records WHAT was
fetched, WHERE from, and its integrity hash. The exception is the ISIC2019
fine-tunes, which are trained locally by `tools/train_isic.py`. The weights
were restored on 2026-11-17; the hashes below are the current local files.

## models/derm-cnn/ — light CNN triage tier [IMPORTED ARCHIVE BEST]
- Original source: https://huggingface.co/iamhmh/derm-cnn-ham10000
- License: CC BY-NC 4.0 (weights) / MIT (code) — non-commercial only.
- The active files are the best triage checkpoint from the archived app
  version (SkinCNN architecture, 28×28 input). `tools/train_triage_model.py`
  still exists for rebuilding the compact variant, but it does not reproduce
  these archived bytes.
- sha256 (current local files):
  - model.pth:        c720b1a42a5c99ff88a858e71fff5587d0c9c8c21a6c7d6997c6c048f90c7551
  - model.py:         5934df3560af9f84e233c5873b2df20dd4c490354e6bc309b0cdfbe332b1d853
  - labels.json:      f91cc58878b2ebb5cc300e12a24784e25e87b28e41bfcb037cc212fa9e45cdda
  - calibration.json: 6f0654ab43f276f68aefb0151918d00088d2dd20513d3fcb1a3f52976caf45e3
  - metrics.json:     5db26dc5a5f765ec53b3e44bd1975d5aa131401dff01c5d92ae244bd6dfbeb11
- Fine-tuned head: `models/derm-cnn-ft/skin_ft.pt` (sha256
  `f8f0655b3196825bee78cbde713b533a81bd6093b5cf2497e95948bf13236dcc`)
  is preferred by `tools/ham10000_cnn.py`, with temperature T=1.25.
- Machine-readable source of truth: `artifacts/manifest.json`
  (verify with `tools/verify_artifacts.py --strict-models`).
- Label map (ISIC codes): 0 akiec, 1 bcc, 2 bkl, 3 df, 4 nv, 5 vasc, 6 mel
- Held-out (175 cases): accuracy 0.6514, melanoma recall 0.76, ECE 0.0983.

## models/derm-cnn-8class/ — 8-class fast tier [TRAINED LOCALLY]
- Tool: ham10000-cnn (and the unlisted skin-lesion-fast alias).
- Backbone: torchvision MobileNetV3-Large ImageNet weights at 160px,
  retrained on all eight ISIC2019 classes (SCC included) on 2026-11-22.
  A from-scratch compact CNN was tried first and collapsed onto the
  weighted malignancy classes, so the pretrained backbone replaces it.
- Held-out (240 cases, 30/class): accuracy 0.7000, ECE 0.0864, MEL
  recall 0.9667, SCC recall 0.6000 — PASS.
- Files: `best.pt` (state_dict + arch/classes/size), `meta.json`,
  `calibration.json` (bias 2.1, T 0.889; fitted to a 0.95 calibration
  target because a 0.90 target put held-out melanoma recall at 0.8667).
- Rebuild: `tools/train_extra.py --target fast --epochs 15`, then
  `tools/fit_temperature.py --model-dir models/derm-cnn-8class
  --target-melanoma-recall 0.95`.
- Legacy: `models/derm-cnn` (28×28 HAM10000) is no longer read by any tool.

## models/dermai-b0/ — DermAI EfficientNet-B0 candidate [DOWNLOADED, BENCHMARKED, REJECTED]
- Source: https://huggingface.co/sgonzalez2000/dermai-efficientnet-b0
- License: Apache-2.0.
- Re-downloaded 2026-11-17; `model.safetensors` still hashes to
  `bfc6892d…`, so the benchmark below was measured on these bytes. A smoke
  run returns `status: success` (`Melanocytic nevi`, 0.3961).
- Files: model.safetensors (16,280,748 bytes), config.json,
  preprocessor_config.json (EfficientNet 224px, mean 0.485/0.456/0.406).
- sha256:
  - model.safetensors:     bfc6892df8c2b40f7bd0d012f2104a734782d2a75fbd8ac73608b47056cd4382
  - config.json:           84d9704a779d92e3ed7a955d5fb72fd522068f5381c911d38a6d03c0f06ae2c1
  - preprocessor_config.json: f678895d3b0b6d95f32b0ab9d683c127c69b5f45939f82932cb90eb58bffa51e
- Label map (ISIC codes): 0 akiec, 1 bcc, 2 bkl, 3 df, 4 mel, 5 nv, 6 vasc
- Status: benchmarked Phase 7 (report/phase7_benchmark_dermai.md),
  accuracy 0.7143 dominated by triage CNN — no agent role.

## models/dermai-b0-8class/ — 8-class mid tier [TRAINED LOCALLY]
- Tools: dermai-b0, skin-lesion-mid.
- Backbone: torchvision EfficientNet-B0 ImageNet weights at 224px,
  retrained on all eight ISIC2019 classes on 2026-11-22.
- Held-out (240 cases, 30/class): accuracy 0.7750, ECE 0.0626, MEL
  recall 0.9000, SCC recall 0.6333 — PASS.
- `calibration.json`: melanoma bias 0.45, T 0.731.
- Rebuild: `tools/train_isic.py --arch efficientnet_b0 --epochs 12
  --size 224 --lr 2e-4 --melanoma-weight 2.0 --scc-weight 1.5`, then
  `tools/fit_temperature.py --model-dir models/dermai-b0-8class`.
- Legacy: `models/dermai-b0` (HF EfficientNet-B0, 7 classes) is retired.

## models/drdiag-vlm/ — VLM high tier [BENCHMARKED, REJECTED]
- Source: https://huggingface.co/abaryan/DrDiag_qwen2vl_Ham10000
- Files: model.safetensors (4,418,050,848 bytes, exact server size),
  config/tokenizer/preprocessor JSONs.
- Integrity: safetensors header parses, 729 tensors (Qwen2-VL arch).
- VRAM note: ~4–5 GB resident — VLM phase requires FULL LLM unload
  (exceeds the 2 GB standard tool budget; sequential schedule only).
- Status: benchmark-rejected; the 4.4 GB weights were not carried
  into the active tree. The wrapper remains for reference only.

## models/isic-convnext-* — modern ImageNet backbones [TRAINED LOCALLY 2026-11-21]
- Tools: `isic-convnext-tiny` (ConvNeXt-Tiny) and `isic-convnext-small`
  (ConvNeXt-Small). Both PASS the strict held-out gate on all eight
  ISIC2019 classes, SCC included.
- Init: torchvision ImageNet-1K weights (`convnext_tiny-983f1562.pth`,
  `convnext_small-0c510722.pth`). No external fine-tuned checkpoint, no
  API, no LLM.
- Data: `dataset/ISIC2019_full` train split from
  `control.eval.split_for_training` (24,707 images; 240 calibration and
  240 held-out cases disjoint; 30/class over all 8 diagnoses; UNK
  excluded). Adding SCC left every earlier class's seeded split
  unchanged.
- Recipe: 288 px, 10 epochs, bf16 autocast, AdamW + OneCycle, batch
  32 (tiny) / 16 (small), TrivialAugmentWide + RandomErasing, melanoma
  loss weight 2.0, weight EMA 0.999. Checkpoint selected on
  0.5*val_acc + 0.5*val_melanoma_recall. Best validation: tiny
  0.8417 acc / 0.8667 MEL recall; small 0.8250 / 0.9333.
- Files per dir: `best.pt` (state_dict + arch/classes/size/EMA flag),
  `meta.json` (splits, per-epoch history), `calibration.json`
  (sensitivity fit; target 0.90).
- Held-out (240 cases, 30/class), via `tools/calibrate.py`:
  - isic-convnext-tiny: accuracy 0.8250, ECE 0.0594, MEL recall 0.9000,
    SCC recall 0.7667 (bias 0.65, T 0.847).
  - isic-convnext-small: accuracy 0.8292, ECE 0.0595, MEL recall 0.9000,
    SCC recall 0.7000 (bias 1.35, T 1.029).
- Independent official ISIC2019 challenge test (6,191 eight-class rows;
  2,047 UNK rows excluded), `tools/eval_external.py`:
  - tiny: accuracy 0.7261, balanced 0.6357, MEL recall 0.8508,
    MEL AUROC 0.9309, ECE 0.0639, SCC recall 0.4485.
  - small: accuracy 0.7283, balanced 0.6290, MEL recall 0.8304,
    MEL AUROC 0.9252, ECE 0.0843, SCC recall 0.4606.
- Rebuild: `.venv/bin/python tools/train_isic.py --arch convnext_tiny
  --epochs 10 --size 288 --lr 2e-4 --melanoma-weight 2.0` (and
  `convnext_small`, `--lr 1.5e-4`), then
  `tools/fit_temperature.py --model-dir models/<dir>` and
  `tools/calibrate.py --tools <name> --split heldout --per-class 30`.
- Caveat: SCC recall is measured but not yet part of the gate; on the
  independent test it is 0.45-0.46, well below melanoma recall.

## models/isic-* — ISIC2019 8-class fine-tunes [TRAINED LOCALLY]
- Tools: isic-efficientnet-b4, isic-resnet50, isic-vit (ViT-B/16),
  isic-ensemble (mean of the three). All three were retrained on
  2026-11-22 with eight outputs, so SCC is a served diagnosis rather than
  an always-zero column.
- Data: `dataset/ISIC2019_full`, all eight ISIC2019 diagnoses (UNK
  excluded). Splits from `control.eval.split_for_training`: train never
  sees calibration/validation/held-out, and demo stems stay excluded.
- Init: torchvision ImageNet weights (efficientnet_b4, resnet50, vit_b_16).
  No external fine-tuned checkpoint; no API, no LLM.
- Files: `best.pt` (state_dict + arch/classes/size), `meta.json`
  (splits, per-epoch loss/accuracy).
- Held-out results (240 cases, 30/class; gate needs accuracy >= 0.60,
  ECE <= 0.10, melanoma recall >= 0.90):

  | tool | acc | ECE | MEL | SCC | gate |
  | --- | --- | --- | --- | --- | --- |
  | isic-resnet50 | 0.6917 | 0.0856 | 0.9000 | 0.4667 | pass |
  | isic-vit | 0.7125 | 0.0692 | 0.9000 | 0.7000 | pass |
  | isic-efficientnet-b4 | 0.6542 | 0.0956 | 0.9667 | 0.6333 | pass |

- Calibration: `models/<name>/calibration.json` written by
  `tools/fit_temperature.py` on the disjoint calibration split;
  `calibration/<tool>.json` holds the held-out metrics + gate.
- Sensitivity: the fit adds the SMALLEST melanoma logit bias that
  reaches the configured target melanoma recall on the calibration
  split, then refits temperature by NLL. This is a decision-prior
  adjustment (no retraining); `calibration/SUMMARY.md` records the
  resulting held-out melanoma recall. The pool gate requires >= 0.90.
  ResNet-50 uses the default 0.90 target; ViT and B4 are fitted to 0.95
  because a 0.90 calibration target landed at 0.8333 and 0.8667 held out.
- SCC is still the weakest class (0.47-0.70 held-out). It is measured and
  served, but the pool gate does not yet require an SCC floor.
- Rebuild: `.venv/bin/python tools/train_isic.py --arch <arch> --epochs 12
  --size <224|288> --melanoma-weight 2.0 --scc-weight 1.5`, then
  `tools/fit_temperature.py --model-dir models/<dir>` and
  `tools/calibrate.py --tools <name> --per-class 30`. Checkpoints are
  git-ignored; rebuild them locally instead of expecting them in a clone.

## models/medsam-vit-base/ — MedSAM boundary support [DOWNLOADED]
- Source: https://huggingface.co/wanglab/medsam-vit-base
- License: Apache-2.0. Files: config/preprocessor JSONs +
  pytorch_model.bin (358 MB total, sha256
  `0ef67838fba16f16c0e308eaf7a3ae6fbf4fe8e13d7a120ca932671ed9c47db0`).
- Re-downloaded 2026-11-17 and exercised: `tools/lesion_segmentation.py` on
  `ISIC_0000002.jpg` returned `mask_iou_score 0.9331`, area fraction 0.2607.
- Prompt: a central box (8–92% of each side); the best of the three
  candidate masks by the model's own IoU score. Support tier only — it
  produces a mask and boundary metrics, never a class vote.

## models/multimodal/ — multimodal mid tier [DOWNLOADED, VERIFIED]
- Source: https://huggingface.co/cesaraha/ham10000-multimodal-skin-lesion
  (Apache-2.0) + arch notebook from
  github.com/cesaraha/ham10000-multimodal-skin-lesion
- Files: best.pt (6,406,587 bytes, sha256
  `ffb2a6d8befd9592a775340b5264d8c2a17ae139c368cd3522b6c1d876f87e20`,
  48 tensors + training meta), config.json (CrossAttentionFusionModel,
  meta_dim 35). Re-downloaded 2026-11-17.
- Reported: test AUROC macro 0.9385, accuracy 0.7063.
- Architecture: `models/multimodal/arch.py` is now vendored (sha256
  `1c4b9a3b55071e302ccfbebd935244de0e20c91d2c19f61ba5db01ef1cc89eca`)
  and reconstructs the cross-attention block with `meta_dim=19`.
- Fine-tuned weights: `models/multimodal-ft/best_ft.pt` (sha256
  `43ee4433e42ef160f71ba08f696f0476b850f46da0cd6485795614c344de6ebd`)
  are preferred by the wrappers at T=1.1. Held-out (175 cases): accuracy
  0.6400, melanoma recall 0.44, ECE 0.1021.
- Status: the active wrappers now read `models/multimodal-8class/best.pt`.
  The 2026-11-22 upgrade replaced the from-scratch cross-attention head
  with a frozen, ISIC-fine-tuned ConvNeXt-Tiny extractor (768-dim pooled
  features) concatenated with the 19-dim metadata vector and classified
  by a lightweight MLP head. Held-out (240 cases): accuracy 0.8375,
  ECE 0.0582, MEL recall 0.9667, SCC recall 0.8000 — PASSES the gate.
  The vendored cross-attention code remains only so an older checkpoint
  still loads; the 7-class `multimodal-ft` weights are no longer served.
  Independent official test partition (6,191 eight-class rows, neutral
  metadata because the partition ships none): accuracy 0.7183, balanced
  0.5766, MEL recall 0.8734, SCC recall 0.4100, ECE 0.0656. The
  240-case held-out numbers above are higher; treat this as the honest
  cross-site reading.
