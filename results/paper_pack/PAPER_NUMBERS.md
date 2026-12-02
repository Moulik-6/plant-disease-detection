# AgriScan Paper Pack Metrics

Generated automatically by `scripts/build_paper_pack.py`.

## Table 1: Zero-Leakage PlantWild v2 Ingestion Audit

| Metric | Value |
| :--- | ---: |
| Total Images Scanned | 11,488 |
| Mapped to 38 Canonical Classes | 2,548 |
| Unmapped / Skipped | 8,940 |
| Corrupt / Unreadable | 0 |
| Exact SHA-256 Duplicates Dropped | 1 |
| pHash Eval-Leakage Blocked (d <= 8) | 897 |
| pHash Train Duplicates Dropped | 1,650 |
| Net Added to `field_train` | 0 |

## Table 2: Single-Backbone vs. Ensemble Benchmark (`pv_clean_test`, `field_val`, `field_test`, `other_pool`)

| Model | `pv_clean` Acc | `pv_clean` F1 | `field_val` Acc | `field_val` F1 | `field_val` ECE | `field_test` Acc | `field_test` F1 | `field_test` ECE | `field_test` Brier | `other` >=0.9 | MSP AUROC | Energy AUROC | FPR@95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 (v1) | 99.25% | -- | -- | -- | -- | 71.86% | 0.719 | 0.041 | -- | 10.72% | -- | -- | -- |
| EfficientNetV2-S (v1) | 99.25% | -- | 71.16% | -- | 0.049 | 73.00% | 0.727 | 0.039 | -- | 10.08% | 0.687 | -- | -- |
| ViT-B/16 (v1) | 98.73% | -- | -- | -- | -- | 70.97% | 0.701 | 0.049 | -- | 7.56% | -- | -- | -- |
| 3-Model Ensemble (v1) | 99.78% | -- | 72.58% | -- | 0.038 | 75.60% | 0.751 | 0.027 | -- | 3.87% | 0.762 | -- | -- |
| ResNet-50 (v2) | 98.73% | 0.985 | 71.36% | 0.706 | 0.034 | 73.63% | 0.730 | 0.042 | 0.368 | 6.09% | 0.711 | -- | 80.19% |
| EfficientNetV2-S (v2) | 99.03% | 0.987 | 72.38% | 0.719 | 0.054 | 75.54% | 0.758 | 0.044 | 0.355 | 3.63% | 0.679 | -- | 81.42% |
| ViT-B/16 (v2) | 98.81% | 0.986 | 71.36% | 0.710 | 0.037 | 74.52% | 0.738 | 0.037 | 0.367 | 6.39% | 0.736 | -- | 79.09% |
| 3-Model Ensemble (v2) | 99.11% | 0.989 | 74.27% | 0.735 | 0.031 | 77.19% | 0.769 | 0.026 | 0.326 | 2.14% | 0.747 | -- | 79.66% |

### Stage-I Baseline Reference (Lab PV-only vs. Zero-Shot PlantDoc)

| Backbone | Lab Top-1 | Lab Macro-F1 | PlantDoc Zero-Shot Top-1 | PlantDoc Zero-Shot Macro-F1 |
| :--- | ---: | ---: | ---: | ---: |
| ResNet-50 | 99.80% | 0.997 | 16.64% | 0.176 |
| EfficientNetV2-S | 99.88% | 0.998 | 16.76% | 0.169 |
| ViT-B/16 | 99.87% | 0.998 | 17.73% | 0.171 |
| 3-Model Ensemble | 99.93% | 0.999 | 18.58% | 0.192 |

## Table 3: Regime-B v2 Ablations, Lightweight Model & TTA Comparison

| Variant | `pv_clean` Acc | `field_val` Acc | `field_test` Acc | `field_test` F1 | Raw ECE | Cal. ECE | Temp ($T$) | Brier | `other` >=0.9 | MSP AUROC | FPR@95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EfficientNetV2-S (v2, full) | 99.03% | 72.38% | 75.54% | 0.758 | 0.057 | 0.044 | 0.909 | 0.355 | 3.63% | 0.679 | 81.42% |
| No Phone Augmentations | 99.33% | 72.92% | 73.95% | 0.740 | 0.057 | -- | -- | 0.374 | 2.97% | 0.680 | 81.53% |
| No EMA & CutMix | 99.33% | 70.41% | 72.17% | 0.721 | 0.042 | -- | -- | 0.415 | 6.40% | 0.676 | 82.02% |
| EfficientNet-B0 (v2 light) | 98.51% | 70.14% | 72.05% | 0.714 | 0.044 | 0.030 | 0.893 | 0.394 | 4.88% | 0.704 | 83.69% |
| 3-Model Ensemble (v2, TTA=False) | 99.11% | 74.27% | 77.19% | 0.769 | 0.080 | 0.026 | 0.822 | 0.326 | 2.14% | 0.747 | 79.66% |
| 3-Model Ensemble (v2, TTA=True) | 99.11% | 74.34% | 76.94% | 0.768 | 0.079 | -- | -- | 0.331 | 1.97% | 0.756 | 76.75% |

### Lightweight Calibration Summary (`b_v2_light`)

- **Temperature ($T$)**: `0.8934` | **`field_test` ECE**: `0.0435 -> 0.0305` | **`field_test` NLL**: `0.9643 -> 0.9428`
- **Operating Points (`field_test`)**: Youden-$J$ (`tau=0.7095`): acc `87.74%` at `61.69%` coverage (unknown rej `68.59%`) | Keep-90% (`tau=0.3770`): acc `76.29%` at `90.85%` coverage

## Table 4: Per-Stage CPU Latency Breakdown

- **CPU**: 12th Gen Intel(R) Core(TM) i5-1240P | **Threads**: 4 | **PyTorch**: 2.5.1+cpu | **Checkpoints**: Regime B v2

| Pipeline Stage | Median (ms) | p10 (ms) | p90 (ms) | p90/p10 | N | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Quality Gate (Brightness/Blur) | 0.62 | 0.61 | 0.64 | 1.04 | 20 | CPU NumPy/PIL |
| Plant Gate (HSV/ExG) | 1.81 | 1.79 | 2.23 | 1.24 | 20 | CPU NumPy/PIL |
| Predictor: Single (EfficientNetV2-S, TTA=False) | 65.93 | 65.45 | 71.36 | 1.09 | 20 | Regime B v2 |
| Predictor: Single (EfficientNetV2-S, TTA=True) | 130.55 | 129.54 | 134.42 | 1.04 | 20 | Regime B v2, 2x flip |
| Predictor: 3-Model Ensemble (TTA=False) | 238.71 | 234.01 | 247.66 | 1.06 | 20 | Regime B v2 |
| Predictor: 3-Model Ensemble (TTA=True) | 478.75 | 473.10 | 491.30 | 1.04 | 20 | Regime B v2, 2x flip |
| Grad-CAM (Primary Backbone) | 219.49 | 211.63 | 230.93 | 1.09 | 10 | arch=resnet50 |
| Severity Proxy (HSV/ExG + Grad-CAM) | 1.70 | 1.62 | 1.72 | 1.06 | 20 | Heuristic proxy |
| Advisory Engine (IPM Lookup) | 0.08 | 0.08 | 0.09 | 1.10 | 20 | Warm YAML cache |
| End-to-End Pipeline (Ensemble, no Grad-CAM) | 244.30 | 238.95 | 247.98 | 1.04 | 10 | All 5 stages |
| End-to-End Pipeline (Ensemble + Grad-CAM) | 399.76 | 396.19 | 407.33 | 1.03 | 8 | All 5 stages + CAM |

## Field Error Diagnostics (3-Model Ensemble (v2))

- **Metric**: Macro-F1 | **Samples**: 1,574 | **Errors**: 359

### Top Confused Pairs (`field_test`)

| Rank | True Class | Predicted Class | Count | Error Share |
| ---: | :--- | :--- | ---: | ---: |
| 1 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn_(maize)___Northern_Leaf_Blight` | 16 | 4.46% |
| 2 | `Corn_(maize)___Northern_Leaf_Blight` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 13 | 3.62% |
| 3 | `Tomato___Septoria_leaf_spot` | `Tomato___Bacterial_spot` | 13 | 3.62% |
| 4 | `Potato___Early_blight` | `Tomato___Early_blight` | 12 | 3.34% |
| 5 | `Tomato___Bacterial_spot` | `Tomato___Septoria_leaf_spot` | 12 | 3.34% |
| 6 | `Potato___Early_blight` | `Potato___Late_blight` | 10 | 2.79% |
| 7 | `Tomato___Tomato_mosaic_virus` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 10 | 2.79% |
| 8 | `Tomato___Early_blight` | `Tomato___Septoria_leaf_spot` | 9 | 2.51% |
| 9 | `Potato___Late_blight` | `Potato___Early_blight` | 8 | 2.23% |
| 10 | `Tomato___Early_blight` | `Potato___Early_blight` | 8 | 2.23% |

## Generated 300-DPI Figures

- `results/paper_pack/figures/reliability_v1_vs_v2.png`
- `results/paper_pack/figures/lab_vs_field_generalization.png`
- `results/paper_pack/figures/field_test_error_and_crop_breakdown.png`

## Deployment Config & CPU Pipeline Smoke Check

- **Written Config**: `app/config.v2.yaml`
- **v2 Checkpoints Found Locally**: `True`
- **Smoke Check Status**: `passed` (pred=`Apple___healthy`, status=`uncertain`, total_ms=`423.87`)
