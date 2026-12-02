# Error Analysis Report: `field_test`

- **Evaluation Directory**: `/home/ubuntu/plant-disease-detection/runs/b_v2_efficientnet_v2_s/20261201_131239/eval`
- **Dataset Set**: `field_test`
- **Total Samples Evaluated**: 1,574
- **Total Misclassifications**: 385
- **Top-1 Accuracy**: 75.54%

---

## 1. Per-Source Performance Breakdown

| Source | Samples | Correct | Errors | Recall / Accuracy |
|---|---|---|---|---|
| `plantdoc` | 362 | 290 | 72 | **80.11%** |
| `plantwild` | 1,212 | 899 | 313 | **74.17%** |

---

## 2. Top 15 Most Frequent Confusion Pairs

| Rank | True Label | Predicted Label | Count | Share of Errors | Cumulative Share |
|---|---|---|---|---|---|
| 1 | `Tomato___Bacterial_spot` | `Tomato___Septoria_leaf_spot` | 16 | 4.16% | 4.16% |
| 2 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn_(maize)___Northern_Leaf_Blight` | 16 | 4.16% | 8.31% |
| 3 | `Tomato___Septoria_leaf_spot` | `Tomato___Bacterial_spot` | 13 | 3.38% | 11.69% |
| 4 | `Corn_(maize)___Northern_Leaf_Blight` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 11 | 2.86% | 14.55% |
| 5 | `Potato___Early_blight` | `Tomato___Early_blight` | 10 | 2.60% | 17.14% |
| 6 | `Potato___Early_blight` | `Potato___Late_blight` | 9 | 2.34% | 19.48% |
| 7 | `Tomato___Early_blight` | `Tomato___Septoria_leaf_spot` | 9 | 2.34% | 21.82% |
| 8 | `Tomato___Tomato_mosaic_virus` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 8 | 2.08% | 23.90% |
| 9 | `Tomato___Early_blight` | `Potato___Early_blight` | 7 | 1.82% | 25.71% |
| 10 | `Tomato___Bacterial_spot` | `Tomato___Late_blight` | 6 | 1.56% | 27.27% |
| 11 | `Apple___Apple_scab` | `Apple___Cedar_apple_rust` | 5 | 1.30% | 28.57% |
| 12 | `Apple___healthy` | `Blueberry___healthy` | 5 | 1.30% | 29.87% |
| 13 | `Corn_(maize)___Common_rust_` | `Corn_(maize)___Northern_Leaf_Blight` | 5 | 1.30% | 31.17% |
| 14 | `Potato___Late_blight` | `Tomato___Late_blight` | 5 | 1.30% | 32.47% |
| 15 | `Potato___Late_blight` | `Potato___healthy` | 5 | 1.30% | 33.77% |

---

## 3. Ten Weakest Classes (>= 15 Test Samples)

| Rank | Class Name | Samples | Correct | Errors | Recall |
|---|---|---|---|---|---|
| 1 | `Cherry_(including_sour)___Powdery_mildew` | 17 | 6 | 11 | **35.29%** |
| 2 | `Tomato___Bacterial_spot` | 59 | 21 | 38 | **35.59%** |
| 3 | `Tomato___Early_blight` | 69 | 35 | 34 | **50.72%** |
| 4 | `Apple___Black_rot` | 27 | 14 | 13 | **51.85%** |
| 5 | `Potato___Early_blight` | 53 | 28 | 25 | **52.83%** |
| 6 | `Tomato___Septoria_leaf_spot` | 65 | 36 | 29 | **55.38%** |
| 7 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 49 | 28 | 21 | **57.14%** |
| 8 | `Tomato___Tomato_mosaic_virus` | 35 | 22 | 13 | **62.86%** |
| 9 | `Potato___Late_blight` | 56 | 37 | 19 | **66.07%** |
| 10 | `Tomato___Leaf_Mold` | 49 | 33 | 16 | **67.35%** |

---

## 4. Visual Diagnostics Artifacts

- `most_confident_errors.png`: Contact sheet of the 24 most confident erroneous classifications.
- `pair_*.png`: Contact sheets showing 6 example errors for each of the top confusion pairs.
- `per_class_recall.csv`: Full per-class recall statistics.
- `per_source_recall.csv`: Source-level accuracy breakdown.
- `gradcam/`: Grad-CAM saliency explanation panels for 8 correct and 8 error test cases.
