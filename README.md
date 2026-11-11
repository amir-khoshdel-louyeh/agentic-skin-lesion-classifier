# Agentic Skin Lesion Classifier

A local, agent-orchestrated dermoscopy screening workflow: specialised CNN tools, an LLM supervisor loop, an adversarial critic and a deterministic referee that produces a receipt-backed two-part report.

![Agent execution](assets/agent-demo.png)

`Python` · `PyTorch` · `OpenClaw` · `Ollama` · Agentic AI / medical imaging · Research prototype

## At a glance

| | |
|---|---|
| **Idea** | Let an LLM agent choose and sequence specialised vision tools, while deterministic code owns the numbers |
| **Tools** | ConvNeXt-Tiny/Small, ResNet-50, ViT-B/16, EfficientNet-B4, EfficientNet-B0, MobileNetV3-Large (all 8-class ISIC2019, SCC included) |
| **Orchestration** | Quality → brain loop (up to 7 sessions) → critic → specialists → referee |
| **Outputs** | Structured JSON, confidence, Markdown report with re-executed receipts |
| **Tests** | 49 pytest tests: 47 fast deterministic tests, 1 checkpoint integration test, 1 opt-in live contract test |
| **Verified here** | 49-test suite passes on 2026-11-21 (47 fast tests); the calibration pool holds four ISIC2019 models — ConvNeXt-Tiny 0.8250, ConvNeXt-Small 0.8292, ViT 0.7000 and ResNet-50 0.6343 held-out accuracy, all clearing the 0.90 melanoma-recall gate; a bounded live `qwen3:8b` round produced two control-side receipts; no clinical validation |
| **Role** | Solo — agent design, tool contracts, orchestration, reporting |

## Overview

Single-model skin-lesion classifiers produce one number and no audit trail. This project treats the classifier as one tool among several and asks a different question: can an agent coordinate fast and slow models, challenge its own conclusion, and leave a report whose every numeric claim can be re-derived?

The design separates three responsibilities. **LLM agents** decide quality, route, tools and when to stop. **Deterministic code** owns thresholds, VRAM limits, receipt re-execution and the final tally. **The referee** writes the machine-decided part of the report without an LLM. The result is an agentic system that can be wrong in its reasoning but cannot silently invent a probability.

## Pipeline

```text
Input image
   │
   ▼
1. Quality agent ── pass / cleaned / flagged (never diagnoses)
   │
   ▼
2. Brain loop ── supervisor steers up to 7 sessions;
   each session sees the full tool pool and must cite receipts
   │
   ▼
3. Critic ── one post-loop objection with citations, or silence
   │
   ▼
4. Specialists ── max 2 advocate briefs when ≥2 classes are plausible
   │
   ▼
5. Referee (plain code, no LLM) ── counts, thresholds, report
   │
   ▼
Receipt re-execution control-side → two-part Markdown report
```

Every tool call returns a receipt. The control side re-executes those calls to confirm the values that appear in the report, so the narrative cannot drift from the measured output.

## Screenshots

| Structured output | Example report |
|---|---|
| ![](assets/json-output.png) | ![](assets/example-report.png) |

A full end-to-end recording is available as [`assets/system-demonstration.gif`](assets/system-demonstration.gif) (10 MB).

## Tool layer

| Tool | Model | Intended role |
|---|---|---|
| Fast screening | EfficientNet-B0 | Low-latency first pass |
| Balanced screening | EfficientNet-B4 | Accuracy/confidence trade-off |
| High-capacity | ViT-Large | Difficult or ambiguous cases |
| Modern backbones | ConvNeXt-Tiny / ConvNeXt-Small | Retrained on the full ISIC2019 split at 288 px over all eight diagnoses, SCC included; both clear the strict melanoma gate |
| Triage CNN | MobileNetV3-Large, 160 px | Locally trained eight-class screening model (SCC included); clears the gate |
| DermAI | CNN baseline | Independent second opinion |
| VLM | Qwen2-VL | **Rejected after benchmarking** — retained for reference only |

Calibration profiles for each model live in `calibration/`, with a summary in `calibration/SUMMARY.md`. The agent receives calibrated probabilities rather than raw logits.

## Repository structure

```text
agentic-skin-lesion-classifier/
├── main.py                  # CLI entry point
├── orchestrator.py          # Round orchestration
├── skin_agent.py            # Agent-facing facade
├── agents/runner.py         # LLM session runner
├── control/                 # Routing, quality, critic, referee, receipts
├── tools/                   # CNN/VLM tool implementations and manifest
├── prompts/                 # Locked system prompts and doctor-editable prompts
├── openclaw-skills/         # Installed OpenClaw skills
├── calibration/             # Per-model calibration profiles
├── artifacts/               # SHA-256 model/calibration manifest
├── tests/                   # 47 fast tests + 1 integration + 1 live opt-in
└── assets/                  # Demo and report screenshots
```

## Running

```bash
python3 -m venv .venv --system-site-packages
.venv/bin/pip install -r requirements.txt    # or requirements.lock
ollama pull qwen3:8b
openclaw models set "ollama/qwen3:8b"

for skill in quality brain diagnostic critic specialist chat; do
  openclaw skills install --force "./openclaw-skills/$skill"
done

.venv/bin/python main.py --record-index 0      # one round
.venv/bin/python main.py --no-interactive      # all records, sequentially
.venv/bin/python main.py --chat --record 0     # physician debate after a round
.venv/bin/python main.py --record-index 0 --agent-model ollama/qwen3:8b
```

Reports are written to `report/` (git-ignored per-round artefacts). Design notes are in `proposal.tmp` and `plan.tmp`; the tool contract is `tools/manifest.yaml`.

### Desktop GUI

```bash
.venv/bin/python gui.py
```

The GUI has two working surfaces. **Main** lists the 24 demo cases and can add any local image with patient metadata (patient id, age, sex, anatomical site); added cases persist in `report/gui_custom_cases.json` and run through the same chain, with live stage avatars, the grounded Q&A box, a careful route, redo and report opening. **Doctor metrics** edits the three physician thresholds (`borderline_threshold`, `confidence_threshold`, `entropy_threshold`) for every role in `prompts/*.doctor.md`. Saves go through the same validation as `main.py --doctor-check`: bounds 0.60–0.90 and only-more-cautious edits from the factory defaults, so raising a floor or lowering the entropy gate means more referrals. Model calibration files (temperature, melanoma bias) are hash-locked by `artifacts/manifest.json` and remain read-only; refit and regenerate the manifest deliberately.

### Dataset and local triage model

The original development weights were never committed (`models/` is git-ignored), so the following rebuilds the eight-class fast-tier checkpoint from the local ISIC 2019 tree:

```bash
cp -al ../DataSet/. dataset/ISIC2019_full/
.venv/bin/python tools/train_extra.py --target fast --epochs 15
.venv/bin/python tools/fit_temperature.py --model-dir models/derm-cnn-8class
```

The trainer writes `models/derm-cnn-8class/best.pt` and `meta.json`; the fit adds `calibration.json`. The model covers all eight ISIC2019 diagnoses, including SCC; UNK carries no diagnosis and is excluded. `tools/train_triage_model.py` is kept as a forwarding shim so older commands rebuild the same 8-class checkpoint instead of the retired seven-class one. The fitted calibration is read by `tools/ham10000_cnn.py`.

## Verification

- `openclaw --version` reports `2026.7.1-2`; the default agent model was switched from `ollama/qwen3:8b` to `ollama/qwen2.5-coder:14b` for the second orchestration attempt.
- `tools/quality_gate.py --image dataset/ISIC2019_test/ISIC_0000000.jpg` returned `status: success` with `blur_variance 58.21`, `mean_brightness 146.01`, `clipped_fraction 0.0044`, and the `blurry` uncertainty flag.
- The first round completed in 4m38s on `ISIC_0000002.jpg` (quality pass: blur variance 484.86, mean brightness 150.6, clipped fraction 0.0109) and wrote `report/round_0_20261113_165727.md` plus `audit.jsonl`. A later round wrote `report/round_0_20261113_171943.md` after five sessions, but the agent issued no tool command, so both rounds returned `inconclusive — no receipted verdicts`.
- A rerun with `qwen2.5-coder:14b` reached the 700-second timeout without producing a new report; that model was too slow for the full seven-session loop in this environment.
- A bounded live round on 2026-11-16 with `--agent-model ollama/qwen3:8b` completed in **132 s** (11 LLM sessions). Control re-executed `ham10000_cnn` twice with a stable receipt (`7937135c…`) and filled `Dermatofibroma` **0.5594**; the referee returned **suspicious** because the verdict was below the 0.75 borderline threshold. `isic_vit` failed because its checkpoint was absent at the time (now restored). Report: `report/round_0_20261116_100225.md`. The model wrote numbers into its envelope despite the omit instruction; Part A used only receipt-derived values.
- The active triage checkpoint is `models/derm-cnn-8class/best.pt` (MobileNetV3-Large, 160 px), measured on the 240-case held-out split: **accuracy 0.7000**, melanoma recall 0.9667, SCC recall 0.6000, ECE 0.0864 — it passes the gate.
- `tools/ham10000_cnn.py --image dataset/ISIC2019_test/ISIC_0000002.jpg` returned `status: success` with `Melanoma` at `confidence_score 0.7095`, proving the fine-tuned label/checkpoint contract loads.
- `isic-efficientnet-b4`, `isic-vit` and `isic-resnet50` checkpoints are now present; the newly restored classifiers smoke-tested successfully. The best archived checkpoints were merged into `models/` and the old app copy was removed.
- The eight-class ConvNeXt retrain (2026-11-21) adds SCC to the taxonomy and scores on the 240-case held-out split: **Tiny 0.8250** accuracy (ECE 0.0594, MEL recall 0.90, SCC recall 0.767) and **Small 0.8292** (ECE 0.0595, MEL recall 0.90, SCC recall 0.700); both pass the gate. On the official 6,191-image test partition they score 0.7261 / 0.7283 accuracy (SCC recall 0.449 / 0.461). Research evidence only, not a clinical result.
- The 2026-11-22 retrain rebuilt every remaining tier on all eight classes. Held-out (240 cases): ResNet-50 **0.6917** (ECE 0.0856, MEL 0.90, SCC 0.467), ViT-B/16 **0.7125** (0.0692, 0.90, 0.700), EfficientNet-B4 **0.6542** (0.0956, 0.9667, 0.633), B0 mid tier **0.7750** (0.0626, 0.90, 0.633) and MobileNetV3 fast tier **0.7000** (0.0864, 0.9667, 0.600) all pass. The 2026-11-22 fusion upgrade then replaced the from-scratch cross-attention head with a frozen ConvNeXt-Tiny feature extractor plus a clinical-metadata MLP head: fusion **0.8375** (ECE 0.0582, MEL 0.9667, SCC 0.800), the high-tier ensemble **0.8167** (0.0523, 0.9667, 0.800) and image-only `skin-lesion-high` **0.7667** (0.0647, 0.9667, 0.800) now pass the gate too. On the official 6,191-image test partition — which ships no clinical metadata, so fusion used its neutral vector — fusion scores **0.7183** accuracy (balanced 0.5766, MEL 0.8734, SCC 0.41, ECE 0.0656) and the ensemble **0.6734** (0.5577, 0.9103, 0.44, 0.0876).
- `.venv/bin/python -m pytest tests -q` runs the fast tier and reports **47 passed** (integration and live tests deselected). `RUN_LIVE_TESTS=1 .venv/bin/python -m pytest -m live -q` runs the opt-in live contract test. The checkpoint-backed receipt test uses the local triage checkpoint; no fast test starts a model.

## Doctor Q&A tool

`tools/doctor_qa.py` answers a physician's free-text question about a completed round. It first assembles a read-only evidence bundle from the stored round report, per-round audit receipts, the doctor's effective thresholds, the calibration gates and the model-power measurements, then lets the LLM phrase the answer under a locked contract: every claim must cite stored evidence, stored numbers may not be recomputed, and the recorded decision cannot be changed or re-argued. If the evidence cannot answer the question it says `Not in the record — missing evidence: ...`; if the backend fails or returns malformed JSON it falls back to a deterministic answer that restates the decision, receipts and thresholds.

```bash
.venv/bin/python tools/doctor_qa.py --ask "Which rule fired and which tools reported?" --record 3
.venv/bin/python tools/doctor_qa.py --ask "Why was this referred?" --text
.venv/bin/python tools/doctor_qa.py --context --record 3   # evidence bundle, no LLM
.venv/bin/python tools/doctor_qa.py --sources               # what can be cited
```

Without `--record` the newest stored round is used. The GUI chat box and `main.py --ask` use the same grounding. The tool is read-only and research-use only — not a medical diagnosis.

## Model power

`tools/ensemble_power.py` compares single checkpoints, flip test-time augmentation (TTA) and calibrated five-checkpoint ensembles on the official 6,191-image ISIC2019 test partition. That partition was never used for training, checkpoint selection or calibration, and the ensemble weights (plus any melanoma sensitivity bias) are fitted on the disjoint 261-case calibration split, so the numbers below are out-of-sample.

| configuration | accuracy | balanced acc | MEL recall | SCC recall | ECE | MEL AUROC |
|---|---|---|---|---|---|---|
| served ConvNeXt-Tiny | 0.7261 | 0.6357 | 0.8508 | 0.4485 | 0.0639 | 0.9309 |
| best retrained single (`s7_320`) | 0.7498 | 0.6331 | 0.7898 | 0.4303 | 0.0655 | 0.9312 |
| five-checkpoint uniform mean | **0.7519** | 0.6464 | 0.8365 | 0.4727 | **0.0517** | 0.9388 |
| five-checkpoint uniform mean + flips | 0.7496 | **0.6472** | 0.8395 | **0.4788** | 0.0528 | **0.9396** |

The uniform mean is the strongest aggregate result: +2.6 pp accuracy, +1.1 pp balanced accuracy, +2.2 pp SCC recall, lower ECE and higher melanoma AUROC than the served model, at the cost of 1.4 pp melanoma recall. Flip TTA adds at most +0.7 pp accuracy to one checkpoint and is neutral for the ensemble. A temperature fitted on 261 calibration cases did not transfer to the official partition, so raw probabilities are the recommended reading. The fitted melanoma bias is 0.00 because the ensemble already reaches 0.9574 melanoma recall on the calibration split. Reproduce with `.venv/bin/python tools/ensemble_power.py`; the probability cache under `report/power_cache/` makes re-weighting cheap.

## Tests

The 18 former standalone check scripts now run as ordinary pytest tests. They no longer execute assertions at import time or raise `SystemExit`. The default command runs the deterministic fast tier:

```bash
.venv/bin/python -m pytest tests -q
```

| Tier | Command | Requirements |
|---|---|---|
| Fast (default) | `.venv/bin/python -m pytest tests -q` | Python plus `pytest`, `pyyaml`, `pydantic`; no weights or services |
| Integration | `.venv/bin/python -m pytest tests -q -m integration` | Local triage checkpoint and model runtime |
| Live | `RUN_LIVE_TESTS=1 .venv/bin/python -m pytest tests -q -m live` | Local checkpoint, OpenClaw/Ollama stack where applicable |
| All local | `.venv/bin/python -m pytest tests -q -m "not live"` | Fast plus checkpoint integration |

CI (`.github/workflows/tests.yml`) runs the fast tier on Python 3.12 with only `pytest`, `pyyaml` and `pydantic`. The integration and live tiers are explicit local runs because they need model weights and, for live agent traffic, a running OpenClaw/Ollama stack.

Current collection is **49 tests**: 47 fast tests (17 of the 18 converted suites, fourteen deterministic receipt-verification tests, eight inference timeout/retry/model-override tests, one hermetic end-to-end round test, three artefact-integrity tests, one dependency-lock test, two adversarial tool-output tests and one observability test), one checkpoint-backed receipt integration test, and one opt-in live contract smoke test.

Re-verified on 2026-11-17: the fast tier reports **47 passed, 2 deselected**; the checkpoint-backed tier (`.venv/bin/python -m pytest tests -q -m integration`) reports **1 passed** in 18.8 s, executing `tools/ham10000_cnn.py` on `ISIC_0000000.jpg` through the local checkpoint, and the opt-in live tier (`RUN_LIVE_TESTS=1 ... -m live`) reports **1 passed** in 5.1 s. OpenClaw 2026.7.1-2 and Ollama `qwen3:8b` are installed, so the live prerequisites are met; nothing here is clinical evidence.

The receipt tests inject a fake tool executor, so they prove deterministically that an agent's claimed tool becomes evidence only after a successful control-side execution. Failed, invalid, mismatched, non-pool or unexecuted commands return `ran=False` with no class or confidence. Every successful execution also gets a content-addressed ledger entry: `receipt_id`, tool, exit code, duration in milliseconds, and SHA-256 hashes of the exact command, image bytes and stdout. The hash of tool + command + image + stdout + exit code makes the ID stable for identical executions; timing is recorded separately. The report includes the receipt table plus a hash ledger, and `audit.jsonl` carries the same rows under `receipts`.

Control-side tool JSON is parsed through the strict `ToolResult` Pydantic model. Numeric strings, booleans where numbers belong, out-of-range confidence, unknown class names and malformed flag lists are rejected as invalid tool JSON instead of being coerced; a successful diagnostic result must include both a known class and a confidence. The parser also rejects duplicate object keys, `NaN`/`Infinity`, and payloads over one million characters before validation. The same validation is applied to the quality gate, ABCDE/preprocess probes and the careful-path ensemble.

Each round writes `report/events.jsonl`: one JSON object per stage with `schema_version`, `run_id`, `event_id`, timestamp, stage, status, duration and safe categorical/numeric dimensions. Raw steers, prompts and model reasoning stay out of the event stream; the audit and report remain the explanatory record. Event writes are best effort and can never fail a round.

The checkpoint-backed receipt integration test executes the local triage checkpoint; the agent-side guard tests use fake CLI/HTTP backends and do not start Ollama or OpenClaw.

### End-to-end run checker

`tools/verify_e2e_run.py` audits a finished sweep written by `tools/run_isic2019_e2e.py`: report structure and research-use footer, receipt ids and durations, a failure code on every `tool_failed` row, cached rows proving an earlier identical execution, the execution counters, audit receipt hashes plus ABCDE/segmentation evidence, and populated case-detail classes. Its summary prints per-class recall and a truth × output confusion matrix alongside the decision counts, cached rows and failure codes.

```bash
# balanced sweep: 16 cases, two from each of the eight ISIC classes
.venv/bin/python tools/run_isic2019_e2e.py --balanced 16 --seed 20261201

.venv/bin/python tools/verify_e2e_run.py --state report/isic2019_challenge_test_e2e.jsonl \
  --min-cases 16 --require-cache --require-segmentation
```

`--balanced TOTAL` is exact mode with the quotas derived: `16` is two per class, `20` is `3,3,3,3,2,2,2,2` with the remainder going to a seeded subset of classes; UNK images are excluded. It is reproducible from `--seed` and resumable — rerunning the same command continues the same selection (`--limit 4` first is a cheap prefix smoke test, since the selection mixes classes). `--plan` validates and prints the subset without running inference. Drop `--require-segmentation` on a host that cannot hold MedSAM. The checker exits non-zero on any failed invariant.

### Reproducible artefacts and dependencies

`artifacts/manifest.json` is a timestamp-free SHA-256 manifest of every calibration file and every present file under `models/`. Every round enforces it before any inference: tampered or missing calibration fails the round, and missing model files are warnings by default. Pass `--strict-models` to `main.py` (or use the verifier below) to make missing model files fatal:

```bash
.venv/bin/python main.py --record-index 0 --strict-models
.venv/bin/python tools/verify_artifacts.py
.venv/bin/python tools/verify_artifacts.py --strict-models
.venv/bin/python tools/verify_artifacts.py --write   # regenerate after a deliberate rebuild
```

`requirements.lock` pins the installed dependency closure of `requirements.txt` (direct plus transitive, evaluated for this platform), without unrelated host packages. Regenerate it after an intentional dependency change:

```bash
.venv/bin/python tools/lock_requirements.py
.venv/bin/pip install -r requirements.lock
```

The committed lock and manifest were generated on Python 3.14.10 / linux-x86_64. A different platform should regenerate the lock; model hashes remain valid across hosts.

### Inference guards

`control/inference_guard.py` enforces finite per-attempt timeouts, attempt caps and total budgets:

| Path | Default timeout | Attempts | Total budget | Environment prefix |
|---|---:|---:|---:|---|
| OpenClaw session | 600 s | 3 | 900 s | `OPENCLAW_INFERENCE_*` |
| Ollama VLM request | 600 s | 3 | 900 s | `OLLAMA_VLM_INFERENCE_*` |

Timeouts are not retried. OpenClaw retries only its explicit transient-error markers; the direct Ollama VLM path retries only HTTP 429/5xx responses. Oversized environment values are clamped (timeout ≤ 900 s, attempts ≤ 4, total ≤ 1,800 s).

## Design principles

- **The LLM is not the authority.** Authorisation, thresholds, receipts and the final report are deterministic.
- **Receipts over prose.** Every number in the report is re-executed control-side and linked to a content-addressed receipt with command, image and stdout hashes.
- **Two-part reports.** Part A is machine-decided; Part B is LLM-voiced explanation. Deleting Part B changes nothing factual.
- **Prompts are versioned.** System prompts are locked; physician-editable prompts are constrained and validated (`--doctor-check`).
- **Artefacts are hash-checked.** Calibration and model files are recorded in `artifacts/manifest.json`; the dependency closure is pinned in `requirements.lock`.
- **Operations are observable.** Every round emits structured `report/events.jsonl` records with a shared run id, stage timings and decision metadata.

## Tech stack

`Python` · `PyTorch` / `torchvision` / `transformers` · `OpenClaw` · `Ollama` · `PyYAML` · `pydantic` · Markdown reporting

## Disclaimer

This is not a medical device. It must not be used for diagnosis, triage or treatment decisions. All outputs are research artefacts.

## Author

**Amir Khoshdel Louyeh**
[GitHub](https://github.com/amir-khoshdel-louyeh) · [LinkedIn](https://www.linkedin.com/in/amir-khoshdel-louyeh)
