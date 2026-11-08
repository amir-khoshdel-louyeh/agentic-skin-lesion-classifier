# Local calibration report (research use only)

Generated: 2026-11-17T21:59:00.117159+00:00

Gate: n >= 150, accuracy >= 0.6, ECE <= 0.1, melanoma recall >= 0.9. Tools that fail stay out of the pool.

| tool | n | accuracy | balanced acc | ECE | MEL recall | gate |
|------|---|----------|--------------|-----|------------|------|
| dermai-b0 | 175 | 0.5714 | 0.5714 | 0.1803 | 0.3600 | FAIL |
| ensemble-high | 175 | 0.7200 | 0.7200 | 0.0936 | 0.6800 | FAIL |
| ham10000-cnn | 175 | 0.6514 | 0.6514 | 0.0983 | 0.7600 | FAIL |
| isic-efficientnet-b4 | 175 | 0.5486 | 0.5486 | 0.1019 | 1.0000 | FAIL |
| isic-resnet50 | 175 | 0.6800 | 0.6800 | 0.0767 | 0.7600 | FAIL |
| isic-vit | 175 | 0.7200 | 0.7200 | 0.0790 | 0.8000 | FAIL |
| multimodal-fusion | 174 | 0.6437 | 0.6424 | 0.1053 | 0.4400 | FAIL |
| skin-lesion-high | 175 | 0.6686 | 0.6686 | 0.1290 | 0.6400 | FAIL |
| skin-lesion-mid | 175 | 0.5714 | 0.5714 | 0.1803 | 0.3600 | FAIL |

## Per-class recall

- **dermai-b0** (FAIL): actinic 0.24, basal 0.52, benign 0.68, dermatofibroma 0.52, melanoma 0.36, melanocytic 0.92, vascular 0.76
- **ensemble-high** (FAIL): actinic 0.68, basal 0.68, benign 0.48, dermatofibroma 0.84, melanoma 0.68, melanocytic 0.72, vascular 0.96
- **ham10000-cnn** (FAIL): actinic 0.48, basal 0.64, benign 0.48, dermatofibroma 0.76, melanoma 0.76, melanocytic 0.68, vascular 0.76
- **isic-efficientnet-b4** (FAIL): actinic 0.40, basal 0.60, benign 0.44, dermatofibroma 0.16, melanoma 1.00, melanocytic 0.56, vascular 0.68
- **isic-resnet50** (FAIL): actinic 0.40, basal 0.72, benign 0.64, dermatofibroma 0.80, melanoma 0.76, melanocytic 0.72, vascular 0.72
- **isic-vit** (FAIL): actinic 0.52, basal 0.80, benign 0.64, dermatofibroma 0.52, melanoma 0.80, melanocytic 0.80, vascular 0.96
- **multimodal-fusion** (FAIL): actinic 0.76, basal 0.48, benign 0.42, dermatofibroma 0.84, melanoma 0.44, melanocytic 0.64, vascular 0.92
- **skin-lesion-high** (FAIL): actinic 0.68, basal 0.44, benign 0.52, dermatofibroma 0.76, melanoma 0.64, melanocytic 0.80, vascular 0.84
- **skin-lesion-mid** (FAIL): actinic 0.24, basal 0.52, benign 0.68, dermatofibroma 0.52, melanoma 0.36, melanocytic 0.92, vascular 0.76

## Failures

- dermai-b0: accuracy=0.5714 < 0.6; ece=0.1803 > 0.1; melanoma_recall=0.3600 < 0.9
- ensemble-high: melanoma_recall=0.6800 < 0.9
- ham10000-cnn: melanoma_recall=0.7600 < 0.9
- isic-efficientnet-b4: accuracy=0.5486 < 0.6; ece=0.1019 > 0.1
- isic-resnet50: melanoma_recall=0.7600 < 0.9
- isic-vit: melanoma_recall=0.8000 < 0.9
- multimodal-fusion: ece=0.1053 > 0.1; melanoma_recall=0.4400 < 0.9
- skin-lesion-high: ece=0.1290 > 0.1; melanoma_recall=0.6400 < 0.9
- skin-lesion-mid: accuracy=0.5714 < 0.6; ece=0.1803 > 0.1; melanoma_recall=0.3600 < 0.9

Full per-tool metrics (reliability bins, confusion matrix, per-class precision/F1) live in the JSON files next to this summary.

Research use only — not a medical diagnosis.
