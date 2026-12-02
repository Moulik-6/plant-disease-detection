# Error Analysis Report: `field_test`

- **Evaluation Directory**: `/home/ubuntu/plant-disease-detection/results/stage3/b_v2_ensemble`
- **Dataset Set**: `field_test`
- **Total Samples Evaluated**: 1,574
- **Total Misclassifications**: 359
- **Top-1 Accuracy**: 77.19%

---

## 1. Per-Source Performance Breakdown

| Source | Samples | Correct | Errors | Recall / Accuracy |
|---|---|---|---|---|
| `plantdoc` | 362 | 305 | 57 | **84.25%** |
| `plantwild` | 1,212 | 910 | 302 | **75.08%** |

---

## 2. Top 15 Most Frequent Confusion Pairs

| Rank | True Label | Predicted Label | Count | Share of Errors | Cumulative Share |
|---|---|---|---|---|---|
| 1 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | `Corn_(maize)___Northern_Leaf_Blight` | 16 | 4.46% | 4.46% |
| 2 | `Corn_(maize)___Northern_Leaf_Blight` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 13 | 3.62% | 8.08% |
| 3 | `Tomato___Septoria_leaf_spot` | `Tomato___Bacterial_spot` | 13 | 3.62% | 11.70% |
| 4 | `Potato___Early_blight` | `Tomato___Early_blight` | 12 | 3.34% | 15.04% |
| 5 | `Tomato___Bacterial_spot` | `Tomato___Septoria_leaf_spot` | 12 | 3.34% | 18.38% |
| 6 | `Potato___Early_blight` | `Potato___Late_blight` | 10 | 2.79% | 21.17% |
| 7 | `Tomato___Tomato_mosaic_virus` | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 10 | 2.79% | 23.96% |
| 8 | `Tomato___Early_blight` | `Tomato___Septoria_leaf_spot` | 9 | 2.51% | 26.46% |
| 9 | `Potato___Late_blight` | `Potato___Early_blight` | 8 | 2.23% | 28.69% |
| 10 | `Tomato___Early_blight` | `Potato___Early_blight` | 8 | 2.23% | 30.92% |
| 11 | `Tomato___Leaf_Mold` | `Tomato___Late_blight` | 8 | 2.23% | 33.15% |
| 12 | `Tomato___Bacterial_spot` | `Tomato___Late_blight` | 7 | 1.95% | 35.10% |
| 13 | `Soybean___healthy` | `Potato___healthy` | 7 | 1.95% | 37.05% |
| 14 | `Apple___Black_rot` | `Apple___Cedar_apple_rust` | 6 | 1.67% | 38.72% |
| 15 | `Apple___Apple_scab` | `Apple___Cedar_apple_rust` | 5 | 1.39% | 40.11% |

---

## 3. Ten Weakest Classes (>= 15 Test Samples)

| Rank | Class Name | Samples | Correct | Errors | Recall |
|---|---|---|---|---|---|
| 1 | `Cherry_(including_sour)___Powdery_mildew` | 17 | 6 | 11 | **35.29%** |
| 2 | `Tomato___Bacterial_spot` | 59 | 24 | 35 | **40.68%** |
| 3 | `Apple___Black_rot` | 27 | 13 | 14 | **48.15%** |
| 4 | `Potato___Early_blight` | 53 | 26 | 27 | **49.06%** |
| 5 | `Tomato___Early_blight` | 69 | 39 | 30 | **56.52%** |
| 6 | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 49 | 28 | 21 | **57.14%** |
| 7 | `Tomato___Tomato_mosaic_virus` | 35 | 20 | 15 | **57.14%** |
| 8 | `Tomato___Septoria_leaf_spot` | 65 | 42 | 23 | **64.62%** |
| 9 | `Potato___Late_blight` | 56 | 37 | 19 | **66.07%** |
| 10 | `Pepper,_bell___Bacterial_spot` | 30 | 20 | 10 | **66.67%** |

---

## 4. Visual Diagnostics Artifacts

- `most_confident_errors.png`: Contact sheet of the 24 most confident erroneous classifications.
- `pair_*.png`: Contact sheets showing 6 example errors for each of the top confusion pairs.
- `per_class_recall.csv`: Full per-class recall statistics.
- `per_source_recall.csv`: Source-level accuracy breakdown.
- *Grad-CAM skipped or not requested.*
