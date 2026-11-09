# Local calibration report (research use only)

Generated: 2026-11-22T15:17:39.651232+00:00

Gate: n >= 150, accuracy >= 0.6, ECE <= 0.1, melanoma recall >= 0.9. Tools that fail stay out of the pool.

SCC was added on 2026-11-21. Records produced before that date have no SCC row and are shown as 0.00; every current diagnostic tool is retrained on all eight classes.

| tool | n | accuracy | balanced acc | ECE | MEL recall | gate |
|------|---|----------|--------------|-----|------------|------|
| dermai-b0 | 240 | 0.7750 | 0.7750 | 0.0626 | 0.9000 | PASS |
| ensemble-high | 240 | 0.8167 | 0.8167 | 0.0523 | 0.9667 | PASS |
| ham10000-cnn | 240 | 0.7000 | 0.7000 | 0.0864 | 0.9667 | PASS |
| isic-convnext-small | 240 | 0.8292 | 0.8292 | 0.0595 | 0.9000 | PASS |
| isic-convnext-tiny | 240 | 0.8250 | 0.8250 | 0.0594 | 0.9000 | PASS |
| isic-efficientnet-b4 | 240 | 0.6542 | 0.6542 | 0.0956 | 0.9667 | PASS |
| isic-resnet50 | 240 | 0.6917 | 0.6917 | 0.0856 | 0.9000 | PASS |
| isic-vit | 240 | 0.7125 | 0.7125 | 0.0692 | 0.9000 | PASS |
| multimodal-fusion | 240 | 0.8375 | 0.8375 | 0.0582 | 0.9667 | PASS |
| skin-lesion-high | 240 | 0.7667 | 0.7667 | 0.0647 | 0.9667 | PASS |
| skin-lesion-mid | 240 | 0.7750 | 0.7750 | 0.0626 | 0.9000 | PASS |

## Per-class recall

- **dermai-b0** (PASS): actinic 0.70, basal 0.83, benign 0.70, dermatofibroma 0.67, melanoma 0.90, melanocytic 0.83, vascular 0.93, squamous 0.63
- **ensemble-high** (PASS): actinic 0.77, basal 0.87, benign 0.70, dermatofibroma 0.77, melanoma 0.97, melanocytic 0.77, vascular 0.90, squamous 0.80
- **ham10000-cnn** (PASS): actinic 0.60, basal 0.80, benign 0.50, dermatofibroma 0.60, melanoma 0.97, melanocytic 0.63, vascular 0.90, squamous 0.60
- **isic-convnext-small** (PASS): actinic 0.60, basal 1.00, benign 0.77, dermatofibroma 0.83, melanoma 0.90, melanocytic 0.87, vascular 0.97, squamous 0.70
- **isic-convnext-tiny** (PASS): actinic 0.63, basal 0.90, benign 0.70, dermatofibroma 0.87, melanoma 0.90, melanocytic 0.87, vascular 0.97, squamous 0.77
- **isic-efficientnet-b4** (PASS): actinic 0.40, basal 0.73, benign 0.47, dermatofibroma 0.53, melanoma 0.97, melanocytic 0.57, vascular 0.93, squamous 0.63
- **isic-resnet50** (PASS): actinic 0.43, basal 0.87, benign 0.53, dermatofibroma 0.73, melanoma 0.90, melanocytic 0.70, vascular 0.90, squamous 0.47
- **isic-vit** (PASS): actinic 0.43, basal 0.73, benign 0.60, dermatofibroma 0.67, melanoma 0.90, melanocytic 0.73, vascular 0.93, squamous 0.70
- **multimodal-fusion** (PASS): actinic 0.73, basal 0.90, benign 0.67, dermatofibroma 0.83, melanoma 0.97, melanocytic 0.87, vascular 0.93, squamous 0.80
- **skin-lesion-high** (PASS): actinic 0.60, basal 0.90, benign 0.53, dermatofibroma 0.70, melanoma 0.97, melanocytic 0.73, vascular 0.90, squamous 0.80
- **skin-lesion-mid** (PASS): actinic 0.70, basal 0.83, benign 0.70, dermatofibroma 0.67, melanoma 0.90, melanocytic 0.83, vascular 0.93, squamous 0.63

## Failures

- none

Full per-tool metrics (reliability bins, confusion matrix, per-class precision/F1) live in the JSON files next to this summary.

Research use only — not a medical diagnosis.
