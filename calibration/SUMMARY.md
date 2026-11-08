# Local calibration report (research use only)

Generated: 2026-11-21T16:21:14.361568+00:00

Gate: n >= 150, accuracy >= 0.6, ECE <= 0.1, melanoma recall >= 0.9. Tools that fail stay out of the pool.

SCC was added on 2026-11-21. Legacy 7-class checkpoints cannot predict it: their SCC recall is 0.00 and their headline metrics were measured before the class existed.

| tool | n | accuracy | balanced acc | ECE | MEL recall | gate |
|------|---|----------|--------------|-----|------------|------|
| dermai-b0 | 175 | 0.5714 | 0.5714 | 0.1803 | 0.3600 | FAIL |
| ensemble-high | 175 | 0.7200 | 0.7200 | 0.0936 | 0.6800 | FAIL |
| ham10000-cnn | 175 | 0.6514 | 0.6514 | 0.0983 | 0.7600 | FAIL |
| isic-convnext-small | 240 | 0.8292 | 0.8292 | 0.0595 | 0.9000 | PASS |
| isic-convnext-tiny | 240 | 0.8250 | 0.8250 | 0.0594 | 0.9000 | PASS |
| isic-efficientnet-b4 | 175 | 0.5486 | 0.5486 | 0.1019 | 1.0000 | FAIL |
| isic-resnet50 | 175 | 0.6343 | 0.6343 | 0.0720 | 0.9200 | PASS |
| isic-vit | 210 | 0.7000 | 0.7000 | 0.0742 | 0.9333 | PASS |
| multimodal-fusion | 174 | 0.6437 | 0.6424 | 0.1053 | 0.4400 | FAIL |
| skin-lesion-high | 175 | 0.6686 | 0.6686 | 0.1290 | 0.6400 | FAIL |
| skin-lesion-mid | 175 | 0.5714 | 0.5714 | 0.1803 | 0.3600 | FAIL |

## Per-class recall

- **dermai-b0** (FAIL): actinic 0.24, basal 0.52, benign 0.68, dermatofibroma 0.52, melanoma 0.36, melanocytic 0.92, vascular 0.76, squamous 0.00
- **ensemble-high** (FAIL): actinic 0.68, basal 0.68, benign 0.48, dermatofibroma 0.84, melanoma 0.68, melanocytic 0.72, vascular 0.96, squamous 0.00
- **ham10000-cnn** (FAIL): actinic 0.48, basal 0.64, benign 0.48, dermatofibroma 0.76, melanoma 0.76, melanocytic 0.68, vascular 0.76, squamous 0.00
- **isic-convnext-small** (PASS): actinic 0.60, basal 1.00, benign 0.77, dermatofibroma 0.83, melanoma 0.90, melanocytic 0.87, vascular 0.97, squamous 0.70
- **isic-convnext-tiny** (PASS): actinic 0.63, basal 0.90, benign 0.70, dermatofibroma 0.87, melanoma 0.90, melanocytic 0.87, vascular 0.97, squamous 0.77
- **isic-efficientnet-b4** (FAIL): actinic 0.40, basal 0.60, benign 0.44, dermatofibroma 0.16, melanoma 1.00, melanocytic 0.56, vascular 0.68, squamous 0.00
- **isic-resnet50** (PASS): actinic 0.36, basal 0.60, benign 0.52, dermatofibroma 0.72, melanoma 0.92, melanocytic 0.64, vascular 0.68, squamous 0.00
- **isic-vit** (PASS): actinic 0.43, basal 0.77, benign 0.53, dermatofibroma 0.57, melanoma 0.93, melanocytic 0.70, vascular 0.97, squamous 0.00
- **multimodal-fusion** (FAIL): actinic 0.76, basal 0.48, benign 0.42, dermatofibroma 0.84, melanoma 0.44, melanocytic 0.64, vascular 0.92, squamous 0.00
- **skin-lesion-high** (FAIL): actinic 0.68, basal 0.44, benign 0.52, dermatofibroma 0.76, melanoma 0.64, melanocytic 0.80, vascular 0.84, squamous 0.00
- **skin-lesion-mid** (FAIL): actinic 0.24, basal 0.52, benign 0.68, dermatofibroma 0.52, melanoma 0.36, melanocytic 0.92, vascular 0.76, squamous 0.00

## Failures

- dermai-b0: accuracy=0.5714 < 0.6; ece=0.1803 > 0.1; melanoma_recall=0.3600 < 0.9
- ensemble-high: melanoma_recall=0.6800 < 0.9
- ham10000-cnn: melanoma_recall=0.7600 < 0.9
- isic-efficientnet-b4: accuracy=0.5486 < 0.6; ece=0.1019 > 0.1
- multimodal-fusion: ece=0.1053 > 0.1; melanoma_recall=0.4400 < 0.9
- skin-lesion-high: ece=0.1290 > 0.1; melanoma_recall=0.6400 < 0.9
- skin-lesion-mid: accuracy=0.5714 < 0.6; ece=0.1803 > 0.1; melanoma_recall=0.3600 < 0.9

Full per-tool metrics (reliability bins, confusion matrix, per-class precision/F1) live in the JSON files next to this summary.

Research use only — not a medical diagnosis.
