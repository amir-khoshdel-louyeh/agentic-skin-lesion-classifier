# Local calibration report (research use only)

Generated: 2026-11-22T10:24:48.907759+00:00

Gate: n >= 150, accuracy >= 0.6, ECE <= 0.1, melanoma recall >= 0.9. Tools that fail stay out of the pool.

SCC was added on 2026-11-21. Legacy 7-class checkpoints cannot predict it: their SCC recall is 0.00 and their headline metrics were measured before the class existed.

| tool | n | accuracy | balanced acc | ECE | MEL recall | gate |
|------|---|----------|--------------|-----|------------|------|
| isic-resnet50 | 240 | 0.6917 | 0.6917 | 0.0856 | 0.9000 | PASS |

## Per-class recall

- **isic-resnet50** (PASS): actinic 0.43, basal 0.87, benign 0.53, dermatofibroma 0.73, melanoma 0.90, melanocytic 0.70, vascular 0.90, squamous 0.47

## Failures

- none

Full per-tool metrics (reliability bins, confusion matrix, per-class precision/F1) live in the JSON files next to this summary.

Research use only — not a medical diagnosis.
