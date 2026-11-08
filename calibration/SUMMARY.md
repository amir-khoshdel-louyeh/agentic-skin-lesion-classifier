# Local calibration report (research use only)

Generated: 2026-11-22T12:25:10.765612+00:00

Gate: n >= 150, accuracy >= 0.6, ECE <= 0.1, melanoma recall >= 0.9. Tools that fail stay out of the pool.

SCC was added on 2026-11-21. Legacy 7-class checkpoints cannot predict it: their SCC recall is 0.00 and their headline metrics were measured before the class existed.

| tool | n | accuracy | balanced acc | ECE | MEL recall | gate |
|------|---|----------|--------------|-----|------------|------|
| dermai-b0 | 240 | 0.7750 | 0.7750 | 0.0626 | 0.9000 | PASS |
| skin-lesion-mid | 240 | 0.7750 | 0.7750 | 0.0626 | 0.9000 | PASS |

## Per-class recall

- **dermai-b0** (PASS): actinic 0.70, basal 0.83, benign 0.70, dermatofibroma 0.67, melanoma 0.90, melanocytic 0.83, vascular 0.93, squamous 0.63
- **skin-lesion-mid** (PASS): actinic 0.70, basal 0.83, benign 0.70, dermatofibroma 0.67, melanoma 0.90, melanocytic 0.83, vascular 0.93, squamous 0.63

## Failures

- none

Full per-tool metrics (reliability bins, confusion matrix, per-class precision/F1) live in the JSON files next to this summary.

Research use only — not a medical diagnosis.
