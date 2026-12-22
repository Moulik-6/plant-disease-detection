# AgriScan

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Vite](https://img.shields.io/badge/React%20%2B%20Vite-61DAFB?logo=react&logoColor=black)](https://vite.dev/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

AgriScan is an end-to-end **102-class (27-crop)** plant leaf disease screening, calibration, and IPM advisory system built to close the lab-to-field domain gap. Standard models trained solely on controlled PlantVillage captures drop from **99.9%** laboratory accuracy to **~16.2%** on real-world field photos (`14.87%–15.37%` single backbones). Through the 38-class Stage-II/III benchmark (`77.19%` `field_test` on `manifest_v2`) and the v3 **3-family heterogeneous ONNX ensemble** trained on the `93,310`-image `manifest_v3` benchmark, AgriScan reaches **87.06%** PyTorch Top-1 (`0.8393` Macro-F1) and **86.46%** quantized ONNX CPU Top-1 (`0.8342` Macro-F1, `96.53%` agreement) across held-out field images (`n = 4,697`).

---

## Key Features

- **5-Stage Inference Pipeline**: Chains `quality_gate` (exposure and blur checks) -> `plant_gate` (HSV/ExG foliage gate with flat-green-UI rejection) -> `predictor` (v3 3-family ONNX CPU ensemble: `EfficientNetV2-S` 384px FP32 + `DINOv2 ViT-B/14` 392px INT8 + `BioCLIP 2 ViT-L/14` 224px INT8, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, `allow_spinning=0`, `intra_op=4`, `inter_op=1`, optional `crop` conditioning across 27 crops, and hierarchical crop-sum ambiguity guardrail) -> `severity` (HSV/ExG + optional Grad-CAM heuristic proxy) -> `advisory` (102-class active-ingredient IPM guidance in `en`/`te`/`hi`, optional Open-Meteo spray-weather check, and `plot_id` feedback).
- **v3 Geometric-Mean Fusion & Neg-Entropy OOD Gate**: Equal-weight `[0.333333, 0.333333, 0.333334]` geometric-mean probability fusion with shorter-edge `crop` preprocessing reaches **87.06%** Top-1 / **0.8393** Macro-F1 (PyTorch) and **86.46%** Top-1 / **0.8342** Macro-F1 (479.58 MB ONNX CPU bundle). Linear-mean negative entropy OOD gating (`results/v3_ensemble_eval.json`) achieves **0.8671 AUROC** (`4,697` ID vs `8,063` OOD), defaulting to `id_cov_90` (`-2.179649` -> `66.89%` OOD rejection at `89.99%` ID coverage). *(Stage-III v2 38-class PyTorch calibration with $T = 0.8220$ and Helmholtz energy OOD remains preserved via `app/config.v2.yaml`.)*
- **Crop Conditioning & Ambiguity Guardrail**: Optional `crop` filter masks inference logits to a chosen crop before softmax/thresholding; in `auto` mode, the crop-sum ambiguity guardrail flags `needs_crop_confirmation` with top-2 `candidate_crops` when crop-summed margin `< 0.25` or disagrees with top-1 crop (`81.87%` oracle recovery across 8 Stage-III multi-disease crops).
- **Graceful ONNX & Legacy PyTorch Compatibility**: In ONNX-only deployments (`runs/onnx_3fam_v3/` without `.pth` checkpoints), requesting `gradcam=true` returns `gradcam_image=null` (`gradcam_available=false`) with an informative note rather than failing. Legacy Stage-III v2 FP32 checkpoints (`371.38 ms` pinned ONNX vs `497.69 ms` PyTorch) and Grad-CAM remain supported via `APP_BACKEND=pytorch` or `APP_CHECKPOINTS`.
- **Localized React + Tailwind UI**: Ships a React/TypeScript/Vite/Tailwind interface (`en` / `te` / `hi`) syncing all 27 crops dynamically from `GET /classes`, interactive candidate-crop confirmation, Grad-CAM slider/side-by-side viewer, Neg-Entropy OOD diagnostics, offline demo mode, and SQLite history (`app.db`).

---

## Headline Results

### Track B v3 Benchmark (`manifest_v3.csv` — 102 Classes, 27 Crops, `93,310` Rows)

Evaluated on held-out `field_test` (`n = 4,697`, 97 present field classes; 5 PlantVillage-only legacy classes have no field captures) and `other_pool` (`n = 8,063` OOD samples) in [`results/v3_ensemble_eval.json`](results/v3_ensemble_eval.json) and [`results/v3_onnx_parity.json`](results/v3_onnx_parity.json):

| Family / Bundle | Input | Precision / Bundle Size | `field_test` Top-1 | Macro-F1 | CPU Median (ms) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`effnetv2_s`** (`efficientnet_v2_s`) | `384x384` | FP32 (`81.08 MB`) | 83.65% *(PT)* / 83.71% *(ORT)* | 0.7950 / 0.7967 | 94.41 | `99.91%` PT/ORT agree |
| **`dinov2_vitb14`** (`vit_base_patch14_dinov2`) | `392x392` | INT8 (`90.00 MB`) | 85.16% *(PT)* / 82.58% *(ORT)* | 0.8126 / 0.7801 | 597.09 | `90.78%` agree (`0.9138` cos) |
| **`bioclip2_vitl14`** (`bioclip2_vit_l14`) | `224x224` | INT8 (`308.50 MB`) | 80.14% *(PT)* / 80.24% *(ORT)* | 0.7729 / 0.7727 | 562.98 | `93.06%` agree (`0.9953` cos) |
| **v3 3-Family Ensemble (PyTorch)** | Multi-res | BF16/FP32 | **87.06%** | **0.8393** | — | `79.22%` / `81.64%` on v2 38-subset |
| **v3 3-Family Deploy Bundle (ORT CPU)** | Multi-res | **479.58 MB** | **86.46%** | **0.8342** | ~1.25s total | `96.53%` top-1 agree (`-0.60 pp`) |

- **OOD Gate (`linear_mean_negative_entropy`)**: **0.8671 AUROC** (`id_cov_90`: `thr = -2.179649` -> `66.89%` OOD rejection at `89.99%` ID coverage; `id_cov_95`: `thr = -2.621387` -> `50.18%` OOD rejection; `youden_j`: `thr = -1.769097` -> `78.61%` OOD rejection / `79.69%` ID TPR).

### Stage-I / Stage-II / Stage-III Historical Benchmark (`manifest_v2.csv` — 38 Classes, 14 Crops)

Evaluated on the `manifest_v2` (`75,425` rows / `72,186` clusters) locked partitions: `pv_clean_test` (`1,342`), `pv_test` (`8,301`), `field_test` (`1,574`: `362` PlantDoc + `1,212` PlantWild), and `other_pool` (`10,970`: `5,469` `unknown_val` + `5,501` `unknown_test`).

| Stage / Model | `pv_clean` Top-1 | `field_test` Top-1 [95% CI] | Macro-F1 | ECE (Before -> After) | Energy AUROC (Mixed / PW-ID) | PlantDoc / PlantWild |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage-I Lab-Only Ensemble** (`original_ensemble`) | 99.93% | 16.20% [14.3, 18.3] | 0.1615 | 0.4798 | — | 20.2% / 15.0% |
| **Stage-II Mixed Ensemble** (`b_mixed`) | 99.78% | 75.60% [73.2, 78.0] | 0.7514 | 0.0487 -> 0.0269 | — | 82.9% / 73.4% |
| **Stage-III Simplex Ensemble** (`b_v2`, `w3`) | **99.03%** *(99.42% `pv_test`)* | **77.19%** [74.95, 79.46] | **0.7693** | 0.0793 -> **0.0259** | **0.7952** / **0.7857** | **83.98%** / **75.17%** |
| **Stage-III Light** (`EfficientNet-B0`) | 98.51% | 72.05% [69.76, 74.42] | 0.7145 | 0.0435 -> 0.0305 | — | 80.66% / 69.47% |

*(Note: `b_v2_ensemble` unweighted evaluation in `results/stage3/b_v2_ensemble/eval/metrics.json` records `99.11%` `pv_clean_test`, `0.7690` Macro-F1, `84.25%` PlantDoc, and `75.08%` PlantWild; Simplex `w3` metrics in `results/revision_r4_audit.json` / `revision_r6_micro.json` record `99.03%` `pv_clean_test`, `0.7693` Macro-F1, `83.98%` PlantDoc, and `75.17%` PlantWild.)*

See [docs/results.md](docs/results.md) for the full Stage-II/Stage-III benchmarks, OOD ablations, paired cluster-bootstrap CIs, and P-core CPU ONNX latency tables.

---

## Quick Start (Windows)

**Prerequisites:** Python 3.12, Node.js (npm), and Git.

### 1. Clone & Install Dependencies

```powershell
git clone https://github.com/Moulik-6/plant-disease-detection.git
cd plant-disease-detection

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r ml\requirements.txt -r requirements-app.txt

cd frontend
npm.cmd install
cd ..
```

### 2. Obtain Model Weights

- **v3 102-Class ONNX Deploy Bundle (Default, `479.58 MB`)**: Sync `runs/onnx_3fam_v3/` (`effnetv2_s_fp32.onnx`, `dinov2_vitb14_int8.onnx`, `bioclip2_vitl14_int8.onnx`, `class_map.json`) from S3:

```powershell
aws s3 sync s3://plantdoc-checkpoints-results-2026/runs/onnx_3fam_v3/ runs/onnx_3fam_v3/ --exclude "*_fp32.onnx" --include "effnetv2_s_fp32.onnx"
```

- **Legacy Stage-III v2 38-Class PyTorch Checkpoints (Optional)**: Fetches `b_v2` `.pth` checkpoints from the `v1.0-weights` GitHub Release into `runs/`:

```powershell
.\download_weights.ps1
```

### 3. Launch AgriScan

Starts the FastAPI backend (`http://127.0.0.1:8000` using `app/config.yaml` v3 ONNX defaults), starts the React frontend (`http://localhost:8080`), and opens your browser:

```powershell
.\start_agriscan.ps1
```

<details>
<summary>Manual two-terminal launch (or copy <code>.env.example</code>)</summary>

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**

```powershell
.\.venv\Scripts\Activate.ps1
$env:APP_CORS_ORIGINS = "http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173"
$env:APP_BACKEND = "onnx"
$env:APP_ONNX_DIR = "runs/onnx_3fam_v3"
$env:APP_CALIBRATION = "results/v3_ensemble_eval.json"
$env:APP_ORT_ALLOW_SPINNING = "0"
$env:APP_DEVICE = "cpu"
.\.venv\Scripts\python.exe -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Frontend (`http://localhost:8080`)**

```powershell
cd frontend
npm.cmd run dev
```

</details>

---

## Project Structure & Canonical Scripts

```text
plant-disease-detection/
├── app/                   # 5-stage FastAPI backend (PyTorch/ONNX, allow_spinning=0), IPM KB, SQLite DB & fallback UI
├── frontend/              # React 19 + TypeScript + TanStack Start + Vite + Tailwind web application
├── ml/                    # Manifest builder, training pipeline, energy/MSP calibration & evaluation
├── scripts/               # Track B v3 & paper tooling: build_manifest_v3.py, eval_v3_ensemble.py,
│                          #   export_3fam_onnx.py, ec2_train_v3.sh, export_onnx.py, audit_production.py,
│                          #   evaluate_ood_ablation.py, build_paper_pack.py, generate_v27_figures.py, stitch_gradcam.py
│   └── paper_audits/      # Canonical Stage-III audits: run_r3..r6_audit.py, verify_paper_v27.py
├── results/               # Tracked Stage-I/II/III & v3 metrics (`v3_ensemble_eval.json`, `v3_onnx_parity.json`, `manifest_v3_audit.json`)
├── docs/                  # Methodology, data design, reproduction guide, app docs & full benchmarks
├── .env.example           # v3 ONNX backend environment template (plus commented Stage-III v2 overrides)
├── Dockerfile             # CPU inference container (`APP_BACKEND=onnx`, copies `results/v3_*.json` + `stage3/*.json`)
├── download_weights.ps1   # Downloads legacy Stage-III v2 38-class checkpoints from GitHub Release v1.0-weights
└── start_agriscan.ps1     # One-click Windows launcher for FastAPI (:8000, v3 ONNX) + React (:8080)
```

*(Note: IEEEtran submission bundle `v27` is backed up externally; local LaTeX draft directories and superseded audit scripts have been removed from the repository.)*

---

## Documentation

- [docs/results.md](docs/results.md) — Complete Stage-II, Stage-III, and v3 102-class benchmarks, OOD/crop ablations, calibration operating points, and CPU ONNX metrics.
- [docs/methodology.md](docs/methodology.md) — Training regimes, v3 3-family geometric-mean ensemble, neg-entropy OOD gating, and crop-sum ambiguity guardrail.
- [docs/data.md](docs/data.md) — 38-class & 102-class taxonomy harmonization, pHash clustering, `manifest.csv`, `manifest_v2.csv`, and `manifest_v3.csv`.
- [docs/reproduce.md](docs/reproduce.md) — Step-by-step dataset setup, v2/v3 training, ONNX export, and canonical evaluation/audit commands.
- [docs/app.md](docs/app.md) — FastAPI endpoints, v3 ONNX configuration overrides, Quality/Plant gates, Docker, and React integration details.

---

## Limitations & Licensing

- **Domain & Coverage Limits**: On v3 `manifest_v3.csv` (`102` classes), `97` classes have real-world `field_test` captures (`n = 4,697`), while `5` legacy PlantVillage-only classes exist solely in lab imagery (`33/38` in `manifest_v2.csv` `field_test`). `other_pool` evaluates out-of-taxonomy plants rather than non-plant objects.
- **Heuristic Severity & Safe IPM Scope**: `app/severity.py` estimates leaf-area involvement using an HSV/ExG + optional Grad-CAM heuristic proxy (not pixel-segmented ground truth), and `app/knowledge/ipm_cards*.yaml` lists active ingredients only without prescriptive chemical dosage rates across all 102 classes (`en`/`te`/`hi`).
- **Code vs. Dataset Licensing**: Repository source code is licensed under the MIT License ([LICENSE](LICENSE)), and only code, configs, and manifest CSV metadata (`manifest_v2.csv`, `manifest_v3.csv`) are distributed here (no raw imagery or trained weights). Dataset terms: **PlantVillage** (`CC0 1.0`), **PlantDoc** (`CC BY 4.0`), and **PlantWild v1/v2** (`CC BY-NC-ND 4.0`); trained weights incorporating PlantWild must not be redistributed or used commercially ([NOTICE.md](NOTICE.md)).
