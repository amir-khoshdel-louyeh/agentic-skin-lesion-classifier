# Local calibration report (research use only)

Generated: 2026-11-22T13:05:01.415523+00:00

Gate: n >= 150, accuracy >= 0.6, ECE <= 0.1, melanoma recall >= 0.9. Tools that fail stay out of the pool.

SCC was added on 2026-11-21. Records produced before that date have no SCC row and are shown as 0.00; every current diagnostic tool is retrained on all eight classes.

| tool | n | accuracy | balanced acc | ECE | MEL recall | gate |
|------|---|----------|--------------|-----|------------|------|
| ensemble-high | 240 | 0.6917 | 0.6917 | 0.1509 | 0.9667 | FAIL |

## Per-class recall

- **ensemble-high** (FAIL): actinic 0.60, basal 0.87, benign 0.37, dermatofibroma 0.60, melanoma 0.97, melanocytic 0.67, vascular 0.93, squamous 0.53

## Failures

- ensemble-high: ece=0.1509 > 0.1

Full per-tool metrics (reliability bins, confusion matrix, per-class precision/F1) live in the JSON files next to this summary.

Research use only — not a medical diagnosis.
