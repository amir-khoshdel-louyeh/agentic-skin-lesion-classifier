# Clinical readiness

This repository is a **research screening prototype**. No tool here is a
medical device, and its output is not a diagnosis. The engineering work
below closes the gaps that software can close; the remaining gates are
clinical, regulatory and operational, and none of them can be satisfied
by retraining a model.

## What "clinically ready" actually requires

| Requirement | Why it matters | Status here |
|---|---|---|
| Locked intended use, population and contraindications | Determines the evidence package and label | Partial: research-only wording; no formal intended-use statement |
| Full diagnostic taxonomy | A missing class becomes a systematic false negative | **Done: all eight ISIC2019 diagnoses, SCC included** |
| Calibrated probabilities | Clinicians act on thresholds, not raw softmax | Done locally: temperature + melanoma decision bias, ECE reported |
| High melanoma **and SCC** sensitivity | Both are escalated as malignant | Melanoma gated at 0.90; SCC measured but not yet gated |
| External, multi-site validation | Single-dataset accuracy does not transfer | Partial: official ISIC2019 test split; no prospective or multi-site cohort |
| Prospective clinical study | Only evidence of real-world safety/effectiveness | Not done |
| Reader study against dermatologists | Shows workflow benefit and error modes | Not done |
| Subgroup / fairness audit | Performance can differ by skin tone, age, sex, site | Not done (metadata exists for age/sex/site) |
| Dataset-shift and drift monitoring | Scanner, population and protocol drift degrade models | Not done |
| Quality management system (ISO 13485) | Required to design, build and maintain a device | Not done |
| Regulatory clearance (FDA 510(k)/De Novo, EU IVDR) | Legal prerequisite to clinical use | Not done |
| Cybersecurity, privacy, audit trail | Patient data and model integrity | Partial: local-only inference, artifact hashes, audit log |
| Human-factors and workflow integration | Alert fatigue and trust are safety issues | Not done |

## What this change set adds

1. **Eight-class coverage in every diagnostic tool.** The three ISIC
   backbones (ResNet-50, ViT-B/16, EfficientNet-B4) are retrained with an
   SCC output. The HAM10000-family tools, whose training data contains no
   SCC at all, are replaced by local ISIC2019 models: a 160 px
   MobileNetV3-Large fast tier, an EfficientNet-B0 mid tier, and a
   frozen-ConvNeXt-Tiny + clinical-metadata MLP fusion model. Both VLM
   prompts now offer SCC as an option.
2. **Stronger evidence.** Longer schedules, TrivialAugmentWide, weight
   EMA, higher input resolution where affordable, and an explicit SCC loss
   weight. Each model is scored on the same 240-case held-out split
   (30/class) and on the 6,191-image official test partition.
3. **Explicit malignancy handling.** Melanoma *and* SCC predictions at or
   above threshold escalate to `malignancy_vote` in `control/decide.py`,
   so a confident SCC can no longer read as "benign".
4. **Calibration records as a gate.** A tool whose record fails accuracy,
   ECE or melanoma recall stays out of the diagnostic pool even though its
   CLI still runs.

## Measured held-out results (240 cases, 30/class)

| Tier | Tool(s) | Acc | ECE | MEL | SCC | Gate |
|---|---|---|---|---|---|---|
| High | ConvNeXt-Tiny / Small | 0.8250 / 0.8292 | 0.059 | 0.90 | 0.77 / 0.70 | pass |
| High | ResNet-50 / ViT-B/16 / EfficientNet-B4 | 0.692 / 0.713 / 0.654 | 0.069-0.096 | 0.90-0.97 | 0.47-0.70 | pass |
| Mid | EfficientNet-B0 (`dermai-b0`, `skin-lesion-mid`) | 0.7750 | 0.0626 | 0.90 | 0.63 | pass |
| Fast | MobileNetV3-Large (`ham10000-cnn`) | 0.7000 | 0.0864 | 0.97 | 0.60 | pass |
| Mid | Frozen ConvNeXt-Tiny + metadata MLP (`multimodal-fusion`) | 0.8375 | 0.0582 | 0.97 | 0.80 | pass |
| High | Fusion + fast ensemble (`ensemble-high` / `skin-lesion-high`) | 0.817 / 0.767 | 0.052 / 0.065 | 0.97 | 0.80 | pass |

Gate: accuracy >= 0.60, ECE <= 0.10, melanoma recall >= 0.90, n >= 150.

External check — official 6,191-image ISIC2019 partition (no clinical
metadata shipped, so the fusion member used its neutral vector):
`multimodal-fusion` 0.7183 accuracy / 0.5766 balanced / MEL 0.8734 / SCC
0.41 / ECE 0.0656; `ensemble-high` 0.6734 / 0.5577 / 0.9103 / 0.44 /
0.0876. Held-out accuracy does not transfer one-for-one (0.8375 /
0.8167), and fusion melanoma recall falls just under the 0.90 floor on
this partition.

## Minimum path from here to a clinical study

1. **Freeze the intended use.** Specify indication, care setting,
   population, input device, and the action the output triggers. Every
   later decision depends on this.
2. **Lock the label taxonomy and reference standard.** Histopathology
   where available, adjudicated expert consensus otherwise; define how
   UNK/indeterminate cases are handled.
3. **Build a multi-site retrospective cohort** that reflects the intended
   population, including skin tones and anatomies under-represented in
   ISIC2019. Pre-register endpoints (sensitivity/specificity for
   melanoma/SCC, calibration, subgroup performance).
4. **Run a prospective silent-mode study**, then a reader study with
   dermatologists, measuring both stand-alone and assisted performance.
5. **Implement monitoring** (input drift, score drift, subgroup metrics)
   and a post-market surveillance plan before any deployment.
6. **Engage regulatory early** (FDA pre-submission / EU notified body) and
   stand up a QMS. Expect the evidence package, not the model, to set the
   timeline.

## Honest limitations of the current models

- Training and evaluation are ISIC2019-centric; dermoscopic images differ
  from phone cameras and clinical workflows.
- SCC recall is materially lower than melanoma recall on the independent
  test split (~0.45–0.46 for the ConvNeXt models). It is reported but not
  gated, because a gate at that level would empty the pool.
- Held-out numbers (240 cases) are optimistic; the independent test split
  is the better estimate.
- Generative VLM tiers have no calibrated confidence and remain excluded
  from the diagnostic pool.
- No skin-tone, age or sex subgroup audit has been run yet.

Research use only — not a medical diagnosis.
