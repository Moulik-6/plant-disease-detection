# Consolidated Experimental Results & Benchmark Evaluation

This document presents the Stage-II (`results/stage2/`) and Stage-III (`results/stage3/`) benchmark metrics, paired cluster-bootstrap comparisons, leave-one-source-out cross-dataset evaluations, post-hoc calibration and open-set rejection results, CPU latency profiling, and known limitations across all training regimes and architectures.

Stage-II values in [results/stage2/summary_table.csv](../results/stage2/summary_table.csv) are transcribed from the evaluation logs `eval_original.log`, `eval_runs_all.log`, `eval_ablations.log`, `eval_fusion.log`, and `eval_b_eff_vit.log` (produced by `ml/evaluate.py`, stored in the S3 bucket under `queue_logs/`, not in this repository). Stage-III (`b_v2`) values are read directly from [results/stage3/](../results/stage3/) and the corresponding `runs/b_v2_*/eval/metrics.json` outputs.

---

## 1. Evaluation Partitions & Bootstrap Protocol

| Partition | Samples | Clusters / Composition | Evaluation Role |
| :--- | :---: | :--- | :--- |
| **`field_test`** | **1,574** | 1,396 `group_id` clusters; **33 of 38** classes (`362` PlantDoc, `1,212` PlantWild) | Primary held-out real-world field generalization test |
| **`field_val`** | **1,477** | Group-clustered field validation partition | Temperature scaling fit and rejection threshold selection |
| **`pv_clean_test`** | **1,342** | Clean PlantVillage laboratory intersection (`pv_test` &cap; `legacy_split == test`) | Leakage-free in-domain laboratory test |
| **`other_pool`** | **10,970** | Unmapped other crops/diseases (`unknown_val`: 5,469; `unknown_test`: 5,501; 50/50 split by `group_id`, seed 42) | Out-of-taxonomy unknown-plant rejection and AUROC |

All confidence intervals on `field_test` are two-sided **95% group-cluster bootstrap** intervals (resampling perceptual-hash `group_id` clusters with replacement so near-duplicate images are sampled together): 1,000 resamples (`seed = 42`) for single-run accuracies and risk-coverage curves, and 5,000 resamples (`seed = 42`) for paired model differences.

---

## 2. Core Results Across Regimes

The table below is built directly from [results/stage2/summary_table.csv](../results/stage2/summary_table.csv) (`95% CI` cells are shown where present in the evaluation logs).

| Regime | Model / Run | `pv_clean` Top-1 (1,342 imgs) | `field_test` Top-1 (1,574 imgs) [95% CI] | Macro-F1 | ECE | Unknown &ge; 0.9 | PlantDoc Top-1 (362 imgs) | PlantWild Top-1 (1,212 imgs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Originals (Stage-I PV-Only)** | ResNet-50 (`original_resnet50`) | 99.9% | 14.9% [13.0, 16.9] | 0.146 | 0.657 | 43.7% | 18.8% | 13.8% |
| | EfficientNetV2-S (`original_efficientnet_v2`) | 99.9% | 14.9% [13.0, 16.9] | 0.146 | 0.713 | 58.4% | 17.4% | 14.1% |
| | ViT-B/16 (`original_vit`) | 99.7% | 15.4% [13.5, 17.3] | 0.154 | 0.582 | 30.5% | 17.7% | 14.7% |
| | **3-Model Ensemble** (`original_ensemble`) | 99.9% | **16.2%** [14.3, 18.3] | 0.162 | 0.480 | 15.5% | 20.2% | 15.0% |
| **A. PV-Only (New Pipeline)** | ResNet-50 (`a_pv_only_resnet50`) | 100.0% | 16.7% [14.8, 18.7] | 0.165 | 0.677 | 55.1% | 21.5% | 15.3% |
| | EfficientNetV2-S (`a_pv_only_efficientnet_v2_s`) | 99.6% | 15.9% [13.9, 17.8] | 0.165 | 0.685 | 58.1% | 18.8% | 15.0% |
| | ViT-B/16 (`a_pv_only_vit_b_16`) | 99.9% | 17.2% [15.3, 19.2] | 0.173 | 0.610 | 42.5% | 21.8% | 15.8% |
| | **3-Model Ensemble** (`a_pv_only_ensemble`) | 100.0% | **18.6%** [16.4, 20.6] | 0.195 | 0.391 | 9.1% | 23.8% | 17.0% |
| **A + Field Augmentation** | ResNet-50 (`a_field_aug_resnet50`) | 100.0% | 19.1% | 0.177 | 0.418 | 12.8% | 24.6% | 17.4% |
| **B. Mixed (PV + Field)** | ResNet-50 (`b_mixed_resnet50`) | 99.3% | 71.9% [69.4, 74.3] | 0.719 | 0.041 | 10.7% | 79.3% | 69.6% |
| | EfficientNetV2-S (`b_mixed_efficientnet_v2_s`) | 99.3% | 73.0% [70.7, 75.4] | 0.727 | 0.073 | 10.1% | 77.6% | 71.6% |
| | ViT-B/16 (`b_mixed_vit_b_16`) | 98.7% | 71.0% [68.5, 73.5] | 0.701 | 0.049 | 7.6% | 77.1% | 69.1% |
| | **EffNetV2-S + ViT-B/16 Ensemble** (`b_mixed_ensemble_effnet_vit`) | 99.7% | 74.8% | 0.742 | 0.045 | 4.3% | 80.4% | 73.1% |
| | **3-Model Ensemble** (`b_mixed_ensemble_3`) | 99.8% | **75.6%** [73.2, 78.0] | **0.751** | 0.049 | 3.9% | 82.9% | 73.4% |
| **C. Fine-Tune (PV &rarr; Field)** | ResNet-50 (`c_finetune_resnet50`) | 99.6% | 69.6% [67.1, 72.0] | 0.691 | 0.040 | 7.1% | 79.0% | 66.7% |
| | EfficientNetV2-S (`c_finetune_efficientnet_v2_s`) | 99.7% | 69.4% [67.0, 71.8] | 0.686 | 0.046 | 5.3% | 75.1% | 67.7% |
| | ViT-B/16 (`c_finetune_vit_b_16`) | 99.6% | 70.2% [67.8, 72.8] | 0.699 | 0.041 | 6.5% | 78.2% | 67.8% |
| | **3-Model Ensemble** (`c_finetune_ensemble_3`) | 100.0% | **74.3%** [72.0, 76.8] | 0.740 | 0.083 | 2.1% | 82.9% | 71.8% |
| **D. Late Fusion (EffNetV2-S + ViT-B/16)** | Fusion Concat (`d_fusion_concat`) | 99.5% | 74.3% | 0.741 | 0.064 | 17.0% | 79.0% | 72.9% |
| | Fusion Gated (`d_fusion_gated`) | 99.6% | 73.1% | 0.729 | 0.076 | 12.4% | 78.2% | 71.6% |
| **E. Leave-One-Source-Out (EffNetV2-S)** | Held-Out PlantWild (`e_exclude_plantwild_efficientnet_v2_s`) | 99.6% | 53.6% | 0.485 | 0.266 | 12.5% | 75.7% | 47.0% |
| | Held-Out PlantDoc (`e_exclude_plantdoc_efficientnet_v2_s`) | 99.6% | 70.3% | 0.707 | 0.086 | 10.0% | 70.4% | 70.3% |

Mixed training (**B**) is 0.3-1.0 points lower than the originals and **C** on `pv_clean_test` (4-13 of 1,342 images), about the size of the &plusmn;0.5 point sampling margin of that test set.

### Key Findings
- **Field data dominates pixel augmentation**: Strong field augmentations alone (`a_field_aug_resnet50` vs `a_pv_only_resnet50`) raise `field_test` accuracy by only **+2.4 pp [+0.6, +4.0]** (`16.7% -> 19.1%`), whereas co-training with real field samples (`b_mixed_resnet50`) jumps by **+52.8 pp [+49.7, +55.8]** (`19.1% -> 71.9%`, ECE `0.418 -> 0.041`).
- **Joint mixed training vs. sequential fine-tuning on single backbones**: Mixed training (**B**) is 0.3-1.0 points lower than the originals and **C** on `pv_clean_test` (4-13 of 1,342 images), about the size of the &plusmn;0.5 point sampling margin of that test set. On `field_test`, **B** outperforms **C** on ResNet-50 (**+2.3 pp [+0.4, +4.2]**) and EfficientNetV2-S (**+3.6 pp [+1.3, +6.0]**), and is comparable on ViT-B/16 (**+0.8 pp [-1.1, +2.7]**).
- **Learned late fusion vs. simple probability averaging**: Learned late fusion does not improve on simple probability averaging of the same two backbones: concat is statistically indistinguishable (**-0.5 pp [-1.7, +0.7]**) and gated is worse (**-1.7 pp [-3.0, -0.3]**); the 3-model ensemble reaches **75.6% [73.2, 78.0]**.

---

## 3. Paired Cluster Bootstrap Comparisons (`field_test`)

Values below are from [results/stage2/comparisons.json](../results/stage2/comparisons.json) (`n = 1,574`, `1,396` `group_id` clusters, `n_boot = 5,000`, `seed = 42`), oriented consistently as the first-named model minus the second-named model in percentage points (pp).

| Comparison (first model minus second model) | Top-1 difference, first minus second (pp) [95% CI] | Exact JSON Diff [95% CI] | Macro-F1 difference, first minus second (pp) [95% CI] | `P(first > second)` (Top-1) | Discordant |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3-Model Ensemble (B) vs EfficientNetV2-S (B)** | **+2.6** [+1.2, +4.0] | +2.60 [+1.22, +4.02] | +2.47 [+1.07, +3.97] | 99.96% | 79 / 38 |
| **Mixed (B) vs Fine-Tune (C) — EfficientNetV2-S** | **+3.6** [+1.3, +6.0] | +3.62 [+1.34, +5.97] | +4.08 [+1.71, +6.54] | 99.88% | 173 / 116 |
| **Mixed (B) vs Fine-Tune (C) — ResNet-50** | **+2.3** [+0.4, +4.2] | +2.29 [+0.38, +4.24] | +2.82 [+0.72, +5.00] | 99.04% | 139 / 103 |
| **Mixed (B) vs Fine-Tune (C) — ViT-B/16** | **+0.8** [-1.1, +2.7] | +0.76 [-1.15, +2.73] | +0.16 [-1.92, +2.25] | 79.24% | 117 / 105 |
| **Field Aug (`A + field_aug`) vs `A` — ResNet-50** | **+2.4** [+0.6, +4.0] | +2.35 [+0.57, +4.04] | +1.21 [-0.73, +3.16] | 99.50% | 112 / 75 |
| **Mixed (B) vs `A + field_aug` — ResNet-50** | **+52.8** [+49.7, +55.8] | +52.80 [+49.68, +55.82] | +54.24 [+51.27, +57.16] | 100.00% | 886 / 55 |
| **Fusion Concat vs EffNet+ViT Ensemble (B)** | **-0.5** [-1.7, +0.7] | -0.51 [-1.73, +0.69] | -0.08 [-1.38, +1.20] | 19.36% | 37 / 45 |
| **Fusion Gated vs EffNet+ViT Ensemble (B)** | **-1.7** [-3.0, -0.3] | -1.65 [-3.01, -0.32] | -1.35 [-2.74, -0.06] | 0.34% | 37 / 63 |
| **Fusion Concat vs EfficientNetV2-S (B) alone** | **+1.3** [+0.4, +2.2] | +1.27 [+0.39, +2.17] | +1.47 [+0.59, +2.43] | 99.64% | 33 / 13 |

Each row reports the first-named model minus the second-named model; the letters A, B and C in regime names are unrelated to this ordering. Discordant counts are (first right and second wrong / second right and first wrong).

---

## 4. Leave-One-Source-Out Cross-Dataset Generalization (`EfficientNetV2-S`)

Evaluates cross-collection generalization between independent field datasets while retaining PlantVillage in mixed training:

| Training Setup | Field Training Data | `field_test` Top-1 | `field_test` PlantDoc (`N = 362`) | `field_test` PlantWild (`N = 1,212`) |
| :--- | :--- | :---: | :---: | :---: |
| **Held-Out PlantWild** (`PV + PlantDoc`) | PlantDoc only (**1,843** training images) | 53.6% | 75.7% | **47.0%** *(held-out)* |
| **Held-Out PlantDoc** (`PV + PlantWild`) | PlantWild only (about **5,256** training images) | 70.3% | **70.4%** *(held-out)* | 70.3% |
| **Regime B Reference** (`PV + PlantDoc + PlantWild`) | Both PlantDoc and PlantWild | 73.0% | 77.6% | 71.6% |

**Interpretation**: The two held-out-source runs differ both in field training size (**1,843** PlantDoc field training images vs about **5,256** PlantWild ones) and in source difficulty (every model in Section 2 scores higher on PlantDoc than on PlantWild), so the effect of data source and training sample amount cannot be separated from these two runs alone. In addition, the held-out PlantDoc test set contains **362 images**, so its 95% confidence interval around **70.4%** is about **&plusmn;4.7 percentage points**.

---

## 5. Calibration & Unknown-Plant Rejection

### 5.1 Pre-Calibration Miscalibration & Open-Set Overconfidence
- **Domain Shift Overconfidence**: Stage-I PlantVillage-only models produce severe miscalibration on `field_test` (**ECE 0.582–0.713** individually, **0.480** ensemble) and assign &ge; 0.90 confidence to **30.5%–58.4%** of out-of-taxonomy `other_pool` plant images individually (**15.5%** ensemble).
- **Mixed Training Regularization**: Regime **B** reduces `field_test` ECE to **0.041–0.073** individually (**0.049** for the 3-model ensemble) and cuts high-confidence (&ge; 0.90) predictions on `other_pool` down to **7.6%–10.7%** individually (**3.9%** for the 3-model ensemble).

### 5.2 Post-Hoc Temperature Scaling (`field_val`, 1,477 images &rarr; `field_test` + `unknown_test`)
Scalar temperature $T$ was fitted via L-BFGS on `field_val` and evaluated on `field_test` (1,574 images) and `unknown_test` (5,501 images, separated by `group_id` from 5,469 `unknown_val` images). Sources: [b_effnet.json](../results/stage2/calibration/b_effnet.json) and [b_ensemble.json](../results/stage2/calibration/b_ensemble.json).

| Model | Fitted $T$ | `field_test` ECE Before | `field_test` ECE After | `field_test` NLL (Before &rarr; After) | Known-vs-Unknown AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNetV2-S (B)** | **1.0675** | 0.073 *(0.0733)* | **0.039** *(0.0389)* | 1.1310 &rarr; 1.1282 | **0.687** *(0.6868)* |
| **3-Model Ensemble (B)** | **0.9078** | 0.049 *(0.0487)* | **0.027** *(0.0269)* | 0.8890 &rarr; 0.8699 | **0.762** *(0.7620)* |

### 5.3 Operating Points Chosen on Validation (`field_val` / `unknown_val`) & Tested on `field_test` / `unknown_test`

#### 3-Model Ensemble (`results/stage2/calibration/b_ensemble.json`)
| Operating Point (Criterion on Val) | Calibrated Threshold | Known Coverage (`field_test`) | Accepted Accuracy (`field_test`) | Unknown Rejected (`unknown_test`) | Accepted Samples |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **(a) Max Youden's $J$** | **0.678** *(0.6782)* | **69.2%** *(69.19%)* | **87.6%** *(87.60%)* | **70.7%** *(70.68%)* | 1,089 / 1,574 |
| **(b) Keep &ge; 90% Known (Val)** | **0.429** *(0.4290)* | **90.7%** *(90.66%)* | **80.4%** *(80.448%)* | **35.9%** *(35.94%)* | 1,427 / 1,574 |
| **(c) Reach &ge; 90% Acc at Max Cov (Val)** | **0.825** *(0.8248)* | **53.2%** *(53.24%)* | **91.5%** *(91.53%)* | **83.7%** *(83.73%)* | 838 / 1,574 |

#### EfficientNetV2-S (`results/stage2/calibration/b_effnet.json`, Reference)
- **Max Youden's $J$** (`threshold = 0.8042`): `62.3%` coverage, `85.4%` accepted accuracy, `66.9%` unknown rejected (981 samples).
- **Keep &ge; 90% Known** (`threshold = 0.5024`): `90.2%` coverage, `77.4%` accepted accuracy, `28.4%` unknown rejected (1,419 samples).
- **Reach &ge; 90% Val Acc** (`threshold = 0.9289`): `0.25%` test coverage (4 samples), `75.0%` accepted accuracy, `99.8%` unknown rejected — demonstrating that a single backbone lacks sufficient calibrated separation to sustain a &ge; 90% accuracy operating region, whereas the 3-model ensemble reaches `91.5%` accuracy at `53.2%` coverage and `83.7%` unknown rejection.

Artifacts:
- Reliability diagrams: [b_effnet_reliability.png](../results/stage2/calibration/b_effnet_reliability.png), [b_ensemble_reliability.png](../results/stage2/calibration/b_ensemble_reliability.png)
- Risk-coverage plots: [b_effnet_risk_coverage.png](../results/stage2/calibration/b_effnet_risk_coverage.png), [b_ensemble_risk_coverage.png](../results/stage2/calibration/b_ensemble_risk_coverage.png)

---

## 6. Stage-III (`b_v2`) Results, TTA, Light Mode & Ablations (`results/stage3/`)

Stage-III trains Regime B v2 models on `data/manifest_v2.csv` (`75,425` rows after scanning `11,488` PlantWild v2 images and dropping `897` eval-leakage + `1,651` duplicate samples via `plantwild_v2_ingest_summary.json`) and evaluates them on the identical locked `pv_clean_test` (`1,342`), `field_val` (`1,477`), `field_test` (`1,574`), and `other_pool` (`10,970`) partitions.

### 6.1 Stage-III Benchmark & Ablation Table

| Model / Run | `pv_clean` Top-1 (1,342 imgs) | `field_test` Top-1 (1,574 imgs) [95% CI] | Macro-F1 | Pre-Cal ECE | Unknown &ge; 0.9 | PlantDoc Top-1 (362 imgs) | PlantWild Top-1 (1,212 imgs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50 (`b_v2_resnet50`)** | 98.73% | 73.63% [71.29, 75.96] | 0.7298 | 0.0424 | 6.09% | 82.32% | 71.04% |
| **EfficientNetV2-S (`b_v2_efficientnet_v2_s`)** | 99.03% | 75.54% [73.36, 77.76] | 0.7576 | 0.0565 | 3.63% | 80.11% | 74.17% |
| **ViT-B/16 (`b_v2_vit_b_16`)** | 98.81% | 74.52% [72.36, 76.90] | 0.7377 | 0.0371 | 6.39% | 82.04% | 72.28% |
| **3-Model Ensemble (`b_v2_ensemble`)** | **99.11%** | **77.19%** [74.95, 79.46] | **0.7690** | 0.0793 *(weighted)* | 2.14% | **84.25%** | **75.08%** |
| **3-Model Ensemble + 2x TTA (`b_v2_ensemble_tta`)** | **99.11%** | 76.94% [74.68, 79.36] | 0.7679 | 0.0788 | **1.97%** | **84.25%** | 74.75% |
| **Light (`b_v2_light_efficientnet_b0`)** | 98.51% | 72.05% [69.76, 74.42] | 0.7145 | 0.0435 | 4.88% | 80.66% | 69.47% |
| **Ablation: No Phone Aug (`b_v2_ablation_no_phone`, EffNetV2-S)** | 99.33% | 73.95% [71.65, 76.23] | 0.7397 | 0.0568 | 2.97% | 78.45% | 72.61% |
| **Ablation: No EMA / CutMix (`b_v2_ablation_no_ema_cutmix`, EffNetV2-S)** | 99.33% | 72.17% [69.66, 74.65] | 0.7209 | 0.0421 | 6.40% | 76.24% | 70.96% |

*(Note: `b_v2_ensemble` uses simplex-fitted member weights `[0.2310, 0.3035, 0.4654]` in [b_v2_ensemble.json](../results/stage3/b_v2_ensemble.json); unweighted ensemble evaluation in `results/stage3/b_v2_ensemble/eval/metrics.json` records `field_test` ECE `0.0801` and identical `77.19%` Top-1 / `0.7690` Macro-F1.)*

### 6.2 Stage-III Post-Hoc Temperature Scaling & Operating Points

| Calibration File | Fitted $T$ | `field_test` ECE (Before &rarr; After) | `field_test` NLL (Before &rarr; After) | MSP AUROC | Youden $J$ Threshold &rarr; Cov / Acc / Unk Rej | Keep-90% Threshold &rarr; Cov / Acc / Unk Rej |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **[`b_v2_ensemble.json`](../results/stage3/b_v2_ensemble.json)** | **0.8220** | 0.0793 &rarr; **0.0259** | 0.8008 &rarr; **0.7526** | **0.7469** | `0.7858` &rarr; **59.34%** / **92.08%** / **75.95%** | `0.4325` &rarr; **90.98%** / **81.15%** / **31.72%** |
| **[`b_v2_ensemble_tta.json`](../results/stage3/b_v2_ensemble_tta.json)** | **0.8201** | 0.0788 &rarr; **0.0230** | 0.7990 &rarr; **0.7488** | **0.7465** | `0.7677` &rarr; **62.13%** / **91.82%** / **73.57%** | `0.4324` &rarr; **91.68%** / **81.29%** / **31.38%** |
| **[`b_v2_effnet.json`](../results/stage3/b_v2_effnet.json)** | **0.9095** | 0.0565 &rarr; **0.0443** | 0.8839 &rarr; **0.8640** | 0.6789 | `0.8363` &rarr; 56.93% / 91.74% / 70.91% | `0.4677` &rarr; 90.98% / 80.17% / 26.56% |
| **[`b_v2_light.json`](../results/stage3/b_v2_light.json)** | **0.8934** | 0.0435 &rarr; **0.0305** | 0.9643 &rarr; **0.9428** | 0.7040 | `0.7095` &rarr; 61.69% / 87.74% / 68.59% | `0.3770` &rarr; 90.85% / 76.29% / 27.41% |
| **[`b_v2_ablation_no_phone.json`](../results/stage3/b_v2_ablation_no_phone.json)** | **0.9264** | 0.0568 &rarr; **0.0563** | 0.9372 &rarr; **0.9269** | 0.6799 | `0.8550` &rarr; 54.76% / 91.18% / 72.82% | `0.4792` &rarr; 91.23% / 77.86% / 25.25% |
| **[`b_v2_ablation_no_ema_cutmix.json`](../results/stage3/b_v2_ablation_no_ema_cutmix.json)** | **1.0140** | 0.0421 &rarr; 0.0434 | 1.0687 &rarr; 1.0695 | 0.6759 | `0.7969` &rarr; 56.61% / 87.77% / 69.28% | `0.4590` &rarr; 91.04% / 75.72% / 26.14% |

*(Note: `acc_90_max_cov` on `b_v2_ensemble.json` is threshold `0.7817` &rarr; `59.72%` coverage / `92.02%` accepted accuracy / `75.60%` unknown rejected; on `b_v2_ensemble_tta.json` it is `0.7898` &rarr; `59.59%` coverage / `92.22%` accepted accuracy / `75.77%` unknown rejected. Note that `b_v2_ensemble` unweighted evaluation records `99.11%` `pv_clean_test` and `0.7690` Macro-F1, whereas Simplex-weighted `w3 = [0.2310, 0.3035, 0.4654]` records **99.03%** `pv_clean_test` (`1,329/1,342`, McNemar $p=0.000488$ vs Stage-I `99.93%`), **99.42%** full `pv_test` (`8,301`), **77.19%** `field_test` (`83.98%` PlantDoc / `75.17%` PlantWild), **0.7693** Macro-F1, and **0.0259** ECE in `results/revision_r4_audit.json` & `results/revision_r6_micro.json`.)*

### 6.3 Energy OOD, Dual Gate, Crop Conditioning & Production Audit (`results/`)
- **Energy OOD & Dual Gate (`revision_r4_audit.json`, `revision_r5_micro.json`, `revision_r2_audit.json`)**: Helmholtz energy ($T \cdot \text{logsumexp}(z/T)$) reaches **0.7857** AUROC (PlantWild-ID vs `unknown_test`) and **0.7952** AUROC (mixed-ID vs `unknown_test`, `68.50%` FPR95 vs MSP `0.7469` / `79.66%`). The Dual Gate (`MSP >= 0.4325` & `Energy >= 4.0256`) rejects **47.92%** of `unknown_test` (**52.08%** pass-through = `24.05%` confident + `28.03%` uncertain) at **87.36%** ID coverage and **82.55%** accepted accuracy.
- **8-Crop Conditioning & Ambiguity Guardrail (`revision_r4_audit.json`)**: Across 8 multi-disease crops (`1,274` `field_test` images), crop conditioning raises Top-1 from **74.25%** (auto) to **81.87%** (oracle, `97/123` errors recovered); the crop-sum guardrail recovers **81.08%** (uniform @10% wrong-crop) and **81.01%** (`field_val`-confusion @10% wrong-crop).
- **4-Layer Production Audit ([`production_audit.json`](../results/stage3/production_audit.json))**: Verified `0.0` transform tensor diff (`Resize((224,224))`), exact `0..37` index parity across `.pth`/`.onnx`/`unified_classes.yaml`/`ipm_cards.yaml`, `99.03%` Top-1 on `pv_clean_test` (`1,342` images, `0` confident misclassifications), `0.00%` perturbation flip rate across 14 crops (`168` trials), and `22/22` gate stress passes.
- **P-Core CPU FP32 ONNX Benchmarks (`revision_r4_audit.json`, `revision_r6_micro.json`)**: Pinned to P-cores (`0x0F`, `intra_op=4`, `allow_spinning=0`), FP32 ONNX achieves **371.38 ms** (3-model, **1.34x** over PyTorch `497.69 ms`, `6.77e-7` max logit diff / 0 flips), **108.44 ms** (`2-CNN`), **318.49 ms** (`Eff+ViT`), and **207.46 ms** (`ViT QUInt8`); leaving ORT `allow_spinning=1` degrades 3-model latency to **1,413.36 ms**.

---

## 7. Sources

These values in `results/stage2/summary_table.csv` are transcribed from the evaluation logs `eval_original.log`, `eval_runs_all.log`, `eval_ablations.log`, `eval_fusion.log`, and `eval_b_eff_vit.log` (produced by `ml/evaluate.py`, stored in the S3 bucket under `queue_logs/`, not in this repository).

Tracked machine-readable artifacts in this repository:
- [results/stage2/summary_table.csv](../results/stage2/summary_table.csv)
- [results/stage2/comparisons.json](../results/stage2/comparisons.json)
- `results/stage2/calibration/*.json` ([b_effnet.json](../results/stage2/calibration/b_effnet.json), [b_ensemble.json](../results/stage2/calibration/b_ensemble.json))
- `results/stage3/*.json` ([b_v2_ensemble.json](../results/stage3/b_v2_ensemble.json), [b_v2_ensemble_tta.json](../results/stage3/b_v2_ensemble_tta.json), [b_v2_effnet.json](../results/stage3/b_v2_effnet.json), [b_v2_light.json](../results/stage3/b_v2_light.json), [b_v2_ablation_no_phone.json](../results/stage3/b_v2_ablation_no_phone.json), [b_v2_ablation_no_ema_cutmix.json](../results/stage3/b_v2_ablation_no_ema_cutmix.json))
- `results/stage2/error_analysis/*/summary.md` ([a_effnet/summary.md](../results/stage2/error_analysis/a_effnet/summary.md), [b_effnet/summary.md](../results/stage2/error_analysis/b_effnet/summary.md))

---

## 8. CPU Latency (Laptop, Batch Size 1, Forward Pass on Random Input)

Environment: `Intel i5-1240P, 4 threads, PyTorch 2.5.1 CPU, fp32`

| Configuration | Median (ms) | p10 (ms) | p90 (ms) | Source file |
| :--- | :---: | :---: | :---: | :--- |
| **B EfficientNetV2-S alone** (light mode) | 80.9 | 79.4 | 83.9 | `results/stage2/latency_b_effnet.json` |
| **B 3-model sequential ensemble** | 311.9 | 307.4 | 319.0 | `results/stage2/latency_b_ensemble.json` |
| *ensemble members: ResNet-50* | 69.4 | 67.4 | 73.7 | same file |
| *ensemble members: EfficientNetV2-S* | 82.2 | 80.3 | 84.4 | same file |
| *ensemble members: ViT-B/16* | 159.9 | 157.0 | 165.8 | same file |

---

## 9. Limitations

1. **Shared field sources between train and test**: `field_test` comes from the same field sources (`plantdoc` and `plantwild`) as the field training split. While `group_id` pHash clustering (`d_H <= 4`) prevents near-duplicates from leaking across splits, it does not eliminate shared source collection biases, photographic styles, or web-scraping artifacts.
2. **Unknown-plant set excludes non-plant imagery**: `other_pool` (`unknown_val` / `unknown_test`) contains other crop species and diseases outside the 38-class taxonomy, with **no non-plant images** (e.g., soil, hands, tools, skies, or indoor objects). Rejection metrics therefore measure out-of-taxonomy plant separation, not general out-of-distribution detection.
3. **Partial class field coverage (33 of 38 classes)**: Only 33 of the 38 unified PlantVillage classes have field images in PlantDoc + PlantWild; the remaining 5 classes exist solely in laboratory images and cannot be evaluated in the field.
4. **Label noise in web-scraped field images**: PlantDoc and PlantWild images scraped from online sources exhibit annotation noise, visual ambiguity between early/overlapping symptoms, and multi-leaf backgrounds.
5. **Dataset licensing**: PlantVillage is `CC0 1.0`, PlantDoc is `CC BY 4.0`, and PlantWild v1 is `CC BY-NC-ND 4.0`. This repository distributes code, configs, and `data/manifest_v2.csv` only; raw imagery and trained weights incorporating PlantWild are kept private and must not be redistributed or used commercially.
6. **Single training run per configuration**: Every configuration was trained once, so the reported confidence intervals cover test-set sampling uncertainty but not training randomness (weight initialization, data shuffling, or optimizer stochasticity).
7. **A + field augmentation scope**: `A + field augmentation` was run only for ResNet-50 (`a_field_aug_resnet50`).
8. **Post-hoc configuration selection**: Hyper-parameters and epochs were chosen on validation sets only, but the deployed configuration was chosen after seeing test numbers (a mild selection effect).

---

## 10. Track B v3 102-Class Benchmark & ONNX Parity (`results/v3_*.json`)

Track B evaluates the 3-family warm-start ensemble (`effnetv2_s` `384px`, `dinov2_vitb14` `392px`, `bioclip2_vitl14` `224px`, equal weights `[0.333333, 0.333333, 0.333334]`, geometric-mean fusion) on `data/manifest_v3.csv` (`field_test` `n = 4,697` across `97` present field classes, `other_pool` `n = 8,063`). Sources: [`results/v3_ensemble_eval.json`](../results/v3_ensemble_eval.json) and [`results/v3_onnx_parity.json`](../results/v3_onnx_parity.json).

### 10.1 Per-Model & 3-Family Geometric-Mean Results (`field_test`, `n = 4,697`)

| Model / Ensemble | PT `field_test` Top-1 | PT Macro-F1 | ORT ONNX Artifact (`runs/onnx_3fam_v3/`) | Size (MB) | ORT Top-1 | ORT Macro-F1 | PT/ORT Agree | CPU Median (ms) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`effnetv2_s`** (`384px`) | 83.65% | 0.7950 | `effnetv2_s_fp32.onnx` | 81.08 | 83.71% | 0.7967 | 99.91% | 94.41 |
| **`dinov2_vitb14`** (`392px`) | 85.16% | 0.8126 | `dinov2_vitb14_int8.onnx` | 90.00 | 82.58% | 0.7801 | 90.78% | 597.09 |
| **`bioclip2_vitl14`** (`224px`) | 80.14% | 0.7729 | `bioclip2_vitl14_int8.onnx` | 308.50 | 80.24% | 0.7727 | 93.06% | 562.98 |
| **3-Family Geometric Mean** | **87.06%** | **0.8393** | **All 3 (`479.58 MB` bundle)** | **479.58** | **86.46%** | **0.8342** | **96.53%** | ~1.25s total |

- **Legacy 38-class subset (`n = 1,574`, 33 classes)**: `79.22%` Top-1 (`0.8040` Macro-F1) with full 102-class head; `81.64%` Top-1 (`0.8160` Macro-F1) with restricted 38-class head.

### 10.2 Linear-Mean Negative Entropy OOD Gate (`4,697` ID vs `8,063` OOD)

- **AUROC**: **`0.8671`** (`0.867138`) | **FPR @ 95% ID TPR**: `49.88%` (`threshold = -2.622916`)
- **Operating points**:
  - `id_cov_90` *(default in `app/config.yaml`)*: `threshold = -2.179649` (`89.99%` ID coverage, **`66.89%`** OOD rejection)
  - `id_cov_95`: `threshold = -2.621387` (`95.00%` ID coverage, `50.18%` OOD rejection)
  - `id_cov_98`: `threshold = -3.017971` (`98.00%` ID coverage, `30.70%` OOD rejection)
  - `youden_j`: `threshold = -1.769097` (`79.69%` ID TPR, `78.61%` OOD rejection)
