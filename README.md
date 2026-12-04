# AgriScan

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Vite](https://img.shields.io/badge/React%20%2B%20Vite-61DAFB?logo=react&logoColor=black)](https://vite.dev/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

AgriScan is an end-to-end 38-class plant leaf disease screening, calibration, and IPM advisory system built to close the lab-to-field domain gap. Standard models trained solely on controlled PlantVillage captures drop from **99.9%** laboratory accuracy to **~16.2%** on real-world field photos (`14.9%–15.4%` single backbones), which AgriScan resolves to **77.2%** (`77.19%`) field Top-1 accuracy using mixed-domain training and a temperature-calibrated Stage-III ensemble.

---

## Key Features

- **5-Stage Inference Pipeline**: Chains `quality_gate` (exposure and blur checks) -> `plant_gate` (HSV/ExG foliage gate) -> `predictor` (`ResNet-50` + `EfficientNetV2-S` + `ViT-B/16` ensemble) -> `severity` (HSV/ExG + Grad-CAM heuristic proxy) -> `advisory` (38-class active-ingredient IPM guidance, optional Open-Meteo spray-weather check, and `plot_id` feedback).
- **Calibrated Abstention ($T = 0.822$)**: Simplex ensembling plus post-hoc temperature scaling reduces `field_test` Expected Calibration Error from **0.0793 -> 0.0259**, reaching **92.08%** accepted accuracy (`59.34%` coverage, `75.95%` unknown-plant rejection) at the Youden-$J$ operating threshold (`0.7858`).
- **Grad-CAM + Top-3 Explainability**: Generates spatial Grad-CAM attention heatmaps alongside Top-3 differential diagnoses so users can inspect visual evidence before taking field action.
- **Localized React + Tailwind UI**: Ships a React/TypeScript/Vite/Tailwind interface with live **EN / TE / HI** localization, offline demo mode, and persistent SQLite diagnosis history (`app.db`).

---

## Headline Results

Evaluated on the locked `pv_clean_test` (`1,342` lab images), `field_test` (`1,574` field images across PlantDoc and PlantWild), and `other_pool` (`10,970` out-of-taxonomy plant images) partitions:

| Stage / Model | `pv_clean` Top-1 | `field_test` Top-1 [95% CI] | Macro-F1 | ECE (Before -> After) | Unknown >= 0.9 | PlantDoc / PlantWild |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage-I Lab-Only Ensemble** (`original_ensemble`) | 99.9% | 16.2% [14.3, 18.3] | 0.1615 | 0.4798 | 15.5% | 20.2% / 15.0% |
| **Stage-II Mixed Ensemble** (`b_mixed`) | 99.8% | 75.6% [73.2, 78.0] | 0.7514 | 0.0487 -> 0.0269 | 3.9% | 82.9% / 73.4% |
| **Stage-III Calibrated Ensemble** (`b_v2`) | **99.11%** | **77.19%** [74.95, 79.46] | **0.7690** | 0.0793 -> **0.0259** | **2.14%** | **84.25%** / **75.08%** |
| **Stage-III Light** (`EfficientNet-B0`) | 98.51% | 72.05% [69.76, 74.42] | 0.7145 | 0.0435 -> 0.0305 | 4.88% | 80.66% / 69.47% |

See [docs/results.md](docs/results.md) for the full 22-run Stage-II cross-regime benchmark, Stage-III ablations (`no_phone`, `no_ema_cutmix`), 2x TTA, risk-coverage curves, and paired bootstrap CIs.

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

### 2. Download Stage-III Weights

Fetches the Stage-III `b_v2` checkpoints from the `v1.0-weights` GitHub Release and extracts them into `runs/`:

```powershell
.\download_weights.ps1
```

### 3. Launch AgriScan

Starts the FastAPI backend (`http://127.0.0.1:8000`), starts the React frontend (`http://localhost:8080`), and opens your browser:

```powershell
.\start_agriscan.ps1
```

<details>
<summary>Manual two-terminal launch (without <code>start_agriscan.ps1</code>)</summary>

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**

```powershell
.\.venv\Scripts\Activate.ps1
$env:APP_CORS_ORIGINS = "http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173"
$env:APP_CHECKPOINTS = "runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth"
$env:APP_CALIBRATION = "results/stage3/b_v2_ensemble.json"
$env:APP_DEVICE = "cpu"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Frontend (`http://localhost:8080`)**

```powershell
cd frontend
npm.cmd run dev
```

</details>

---

## How to Use

1. **Upload or Capture**: Drop a leaf image onto the upload card (or use **Choose photo** / **Use camera**) and click **Scan Leaf**.
2. **Check Confidence Tier**: Review the calibrated status banner (**Confident**, **Uncertain**, or **Not recognised** / pre-inference gate retake prompt) and **Top-3 differential diagnoses**.
3. **Inspect Grad-CAM**: Switch between **Slider** and **Side by side** views to compare the input photo against the Grad-CAM attention heatmap.
4. **Review Advisory, Language & History**: Read the grounded **IPM advisory** (triage steps, cultural/biological controls, and active-ingredient options when severity warrants), switch UI language with **EN / TE / HI**, and open the **History** drawer to view or clear past scans.

---

## Project Structure

```text
plant-disease-detection/
├── app/                   # 5-stage FastAPI backend, IPM knowledge base, SQLite DB & fallback UI
├── frontend/              # React 19 + TypeScript + Vite + Tailwind web application
├── ml/                    # Manifest builder, training pipeline, calibration & evaluation scripts
├── results/               # Tracked Stage-I/II/III metrics, calibration JSONs & reliability plots
├── docs/                  # Methodology, data design, reproduction guide, app docs & full benchmarks
├── download_weights.ps1   # Downloads Stage-III b_v2 checkpoints from GitHub Release v1.0-weights
└── start_agriscan.ps1     # One-click Windows launcher for FastAPI (:8000) + React (:8080)
```

---

## Documentation

- [docs/results.md](docs/results.md) — Complete Stage-II and Stage-III benchmark tables, ablations, calibration operating points, and latency metrics.
- [docs/methodology.md](docs/methodology.md) — Training regimes, augmentations, calibration protocol, and evaluation metrics.
- [docs/data.md](docs/data.md) — 38-class taxonomy harmonization, pHash clustering, and split leakage controls.
- [docs/reproduce.md](docs/reproduce.md) — Step-by-step dataset setup, training, and evaluation commands.
- [docs/app.md](docs/app.md) — FastAPI endpoints, configuration overrides, Quality/Plant gates, and React integration details.

---

## Limitations & Licensing

- **Domain & Coverage Limits**: `field_test` covers 33 of 38 classes from web-collected PlantDoc and PlantWild images (5 classes exist only in PlantVillage lab captures), and open-set `other_pool` evaluation covers out-of-taxonomy plants rather than non-plant objects.
- **Heuristic Severity & Safe IPM Scope**: `app/severity.py` estimates leaf-area involvement using an HSV/ExG + optional Grad-CAM heuristic proxy (not pixel-segmented ground truth), and `app/knowledge/ipm_cards.yaml` lists active ingredients only without prescriptive chemical dosage rates.
- **Code vs. Dataset Licensing**: Repository source code is licensed under the MIT License ([LICENSE](LICENSE)), whereas PlantWild v1 is **CC BY-NC-ND 4.0** and PlantVillage/PlantDoc carry separate dataset terms; trained weights and datasets must not be publicly redistributed ([NOTICE.md](NOTICE.md)).
