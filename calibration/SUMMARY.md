# Local calibration report (research use only)

Generated: 2026-11-22T12:34:00.251928+00:00

Gate: n >= 150, accuracy >= 0.6, ECE <= 0.1, melanoma recall >= 0.9. Tools that fail stay out of the pool.

SCC was added on 2026-11-21. Legacy 7-class checkpoints cannot predict it: their SCC recall is 0.00 and their headline metrics were measured before the class existed.

| tool | n | accuracy | balanced acc | ECE | MEL recall | gate |
|------|---|----------|--------------|-----|------------|------|
| ham10000-cnn | 240 | 0.7000 | 0.7000 | 0.0864 | 0.9667 | PASS |

## Per-class recall

- **ham10000-cnn** (PASS): actinic 0.60, basal 0.80, benign 0.50, dermatofibroma 0.60, melanoma 0.97, melanocytic 0.63, vascular 0.90, squamous 0.60

## Failures

- none

Full per-tool metrics (reliability bins, confusion matrix, per-class precision/F1) live in the JSON files next to this summary.

Research use only — not a medical diagnosis.
