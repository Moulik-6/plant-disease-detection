# AgriScan

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React + Vite](https://img.shields.io/badge/React%20%2B%20Vite-61DAFB?logo=react&logoColor=black)](https://vite.dev/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

AgriScan is an end-to-end 38-class plant leaf disease screening, calibration, and IPM advisory system built to close the lab-to-field domain gap. Standard models trained solely on controlled PlantVillage captures drop from **99.9%** laboratory accuracy to **~16.2%** on real-world field photos (`14.87%–15.37%` single backbones), which AgriScan resolves to **77.19%** field Top-1 accuracy using mixed-domain training on the 75,425-image `manifest_v2` benchmark (`72,186` perceptual-hash clusters) and a temperature-calibrated Stage-III Simplex ensemble.

---

## Key Features

- **5-Stage Inference Pipeline**: Chains `quality_gate` (exposure and blur checks) -> `plant_gate` (HSV/ExG foliage gate with flat-green-UI rejection) -> `predictor` (`ResNet-50` + `EfficientNetV2-S` + `ViT-B/16` ensemble on PyTorch or `APP_BACKEND=onnx` with `allow_spinning=0`, optional `crop` conditioning across 14 crops, and hierarchical crop-sum ambiguity guardrail) -> `severity` (HSV/ExG + Grad-CAM heuristic proxy) -> `advisory` (38-class active-ingredient IPM guidance, optional Open-Meteo spray-weather check, and `plot_id` feedback).
- **Calibrated Abstention & Energy OOD ($T = 0.8220$)**: Simplex ensembling (`w3 = [0.2310, 0.3035, 0.4654]`) plus post-hoc temperature scaling reduces `field_test` Expected Calibration Error from **0.0793 -> 0.0259**, reaching **92.08%** accepted accuracy (`59.34%` coverage, `75.95%` unknown-plant rejection) at Youden-$J$ (`0.7858`). Helmholtz energy OOD (`T * logsumexp(logits/T)`) improves known-vs-unknown AUROC to **0.7857** (PlantWild-ID) / **0.7952** (mixed-ID), and the Dual Gate (`MSP >= 0.4325` & `Energy >= 4.0256`) rejects **47.92%** of `unknown_test` (**52.08%** pass-through) at **87.36%** ID coverage (**82.55%** accepted accuracy).
- **Crop Conditioning & Ambiguity Guardrail**: On 8 multi-disease crops (`1,274` `field_test` images), crop conditioning lifts Top-1 accuracy from **74.25%** (auto) to **81.87%** (oracle, `97/123` cross-crop errors recovered), while the crop-sum ambiguity guardrail recovers **81.08%** (uniform wrong-crop) / **81.01%** (`field_val`-confusion wrong-crop) at 10% wrong-crop rate.
- **CPU FP32 ONNX Serving**: P-core pinned (`0x0F`, `intra_op=4`, `allow_spinning=0`) ONNX Runtime achieves **371.38 ms** (3-model, **1.34x** over PyTorch `497.69 ms`, `6.77e-7` max logit diff / 0 flips), **108.44 ms** (2-CNN), and **318.49 ms** (`Eff+ViT`).
- **Localized React + Tailwind UI**: Ships a React/TypeScript/Vite/Tailwind interface (`en` / `te` / `hi`) with a 14-crop selector, interactive crop-confirmation buttons, Grad-CAM slider/side-by-side viewer, offline demo mode, and SQLite history (`app.db`).

---

## Headline Results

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

### 2. Download Stage-III Weights

Fetches the Stage-III `b_v2` checkpoints from the `v1.0-weights` GitHub Release and extracts them into `runs/`:

```powershell
.\download_weights.ps1
```

*(Optional)* Export FP32 ONNX models to `runs/onnx/` for faster CPU inference (`start_agriscan.ps1` auto-selects `APP_BACKEND=onnx` when all 3 `.onnx` files exist):

```powershell
.\.venv\Scripts\python.exe -u scripts/export_onnx.py
```

### 3. Launch AgriScan

Starts the FastAPI backend (`http://127.0.0.1:8000`), starts the React frontend (`http://localhost:8080`), and opens your browser:

```powershell
.\start_agriscan.ps1
```

<details>
<summary>Manual two-terminal launch (or copy <code>.env.example</code>)</summary>

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**

```powershell
.\.venv\Scripts\Activate.ps1
$env:APP_CORS_ORIGINS = "http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173"
$env:APP_CHECKPOINTS = "runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth"
$env:APP_WEIGHTS = "0.23103831256354718,0.3035288108202008,0.46543287661625204"
$env:APP_CALIBRATION = "results/stage3/b_v2_ensemble.json"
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
├── scripts/               # Canonical tooling: export_onnx.py, quantize_vit_onnx.py, benchmark_onnx_vs_pytorch.py,
│                          #   audit_production.py, evaluate_ood_ablation.py, build_paper_pack.py,
│                          #   generate_v27_figures.py, plot_ood_and_crop_ablations.py, stitch_gradcam.py
│   └── paper_audits/      # Canonical audits: run_r3_audit.py, run_r4_audit.py, run_r5_micro_audit.py,
│                          #   run_r6_micro_audit.py, verify_paper_v27.py
├── results/               # Tracked Stage-I/II/III metrics, calibration JSONs, audit reports & plots
├── docs/                  # Methodology, data design, reproduction guide, app docs & full benchmarks
├── .env.example           # Stage-III b_v2 backend environment template (no secrets)
├── Dockerfile             # CPU inference container (copies results/stage3/*.json; mount runs/ at runtime)
├── download_weights.ps1   # Downloads Stage-III b_v2 checkpoints from GitHub Release v1.0-weights
└── start_agriscan.ps1     # One-click Windows launcher for FastAPI (:8000) + React (:8080)
```

*(Note: IEEEtran submission bundle `v27` is backed up externally; local LaTeX draft directories and superseded audit scripts have been removed from the repository.)*

---

## Documentation

- [docs/results.md](docs/results.md) — Complete Stage-II and Stage-III benchmark tables, OOD/crop ablations, calibration operating points, and P-core CPU ONNX latency metrics.
- [docs/methodology.md](docs/methodology.md) — Training regimes, augmentations, calibration protocol, energy/dual gating, and crop-sum ambiguity guardrail.
- [docs/data.md](docs/data.md) — 38-class taxonomy harmonization, pHash clustering, `manifest.csv`, and `manifest_v2.csv`.
- [docs/reproduce.md](docs/reproduce.md) — Step-by-step dataset setup, training, ONNX export, and canonical evaluation/audit commands.
- [docs/app.md](docs/app.md) — FastAPI endpoints, configuration overrides, Quality/Plant gates, Docker, and React integration details.

---

## Limitations & Licensing

- **Domain & Coverage Limits**: `field_test` covers 33 of 38 classes from web-collected PlantDoc and PlantWild images (5 classes exist only in PlantVillage lab captures), and open-set `other_pool` evaluation covers out-of-taxonomy plants rather than non-plant objects.
- **Heuristic Severity & Safe IPM Scope**: `app/severity.py` estimates leaf-area involvement using an HSV/ExG + optional Grad-CAM heuristic proxy (not pixel-segmented ground truth), and `app/knowledge/ipm_cards.yaml` lists active ingredients only without prescriptive chemical dosage rates.
- **Code vs. Dataset Licensing**: Repository source code is licensed under the MIT License ([LICENSE](LICENSE)), and only code, configs, and `data/manifest_v2.csv` metadata are distributed here (no raw imagery or trained weights). Dataset terms: **PlantVillage** (`CC0 1.0`), **PlantDoc** (`CC BY 4.0`), and **PlantWild v1** (`CC BY-NC-ND 4.0`); trained weights incorporating PlantWild must not be redistributed or used commercially ([NOTICE.md](NOTICE.md)).
