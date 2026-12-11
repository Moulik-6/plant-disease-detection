# Project State

> Updated: 2026-12-10 | Branch: `dev/v2-improvements` (`main` stays demo-ready `v1.0-paper` baseline) | S3: `s3://plantdoc-checkpoints-results-2026`

## Current Architecture & App Stack
- **Backend (`app/`)**: Python 3.12 (`.venv`; CI Python 3.13), PyTorch 2.5.1, FastAPI + Pydantic v2 (`app/main.py`, `app/pipeline.py`, `app/settings.py`, `app/predictor.py`), SQLite (`app/db.py`), optional ONNX Runtime (`APP_BACKEND=pytorch|onnx`).
- **5-Stage `app/` Pipeline**: `quality_gate` -> `plant_gate` (HSV/ExG/texture + flat-foliage UI guard) -> `predictor` (auto-loaded calibration `"weights"`, optional `crop` filter, crop-sum ambiguity guardrail returning `crop_filter` / `needs_crop_confirmation` / `candidate_crops`) + Grad-CAM -> `severity` (HSV/ExG + optional Grad-CAM heuristic proxy) -> `advisory` (38-class active-ingredient IPM cards) + optional `weather` + `plot_id` history / `POST /feedback`.
- **Frontend (`frontend/`)**: React 19 + TypeScript + TanStack Start + Vite 8 + Tailwind CSS v4 on `http://localhost:8080`, wired to FastAPI (`http://127.0.0.1:8000` / `http://localhost:8000` via `APP_CORS_ORIGINS`), with optional 14-crop selector (`Auto-detect` + 14 crops) and interactive crop-confirmation buttons (`en`/`te`/`hi`). `app/static/` remains as legacy/fallback UI.
- **Setup & Launch Scripts**: `download_weights.ps1` (fetches Stage-III `b_v2` weights from GitHub Release `v1.0-weights` into `runs/`) and `start_agriscan.ps1` (launches FastAPI `:8000` with `APP_CHECKPOINTS`, `APP_WEIGHTS`, `APP_CALIBRATION` + Vite `:8080`).
- **Current `app/config.yaml` Defaults**: Promoted to Stage-III `b_v2` ensemble (`b_v2_resnet50`, `b_v2_efficientnet_v2_s`, `b_v2_vit_b_16`, simplex weights `[0.2310, 0.3035, 0.4654]`, `results/stage3/b_v2_ensemble.json`, $T = 0.8220$, `confident >= 0.7858`, `uncertain >= 0.4325`); `/health` exposes `weights` and `backend`.
- **ML, ONNX & Audit Tooling**: `ml/analysis/calibrate.py` (`torch.logsumexp` energy OOD scoring + `energy_fpr95`), `scripts/export_onnx.py` (`runs/onnx/`), `scripts/benchmark_onnx_vs_pytorch.py`, `scripts/audit_production.py` (`results/stage3/production_audit.json`).

## Stage-III (`b_v2`) Verified Results (`results/stage3/`)
- **`data/manifest_v2.csv`**: `75,425` rows (`plantwild_v2_ingest_summary.json`: `11,488` scanned, `897` eval-leakage dropped, `1,650` train pHash duplicates + `1` exact duplicate dropped).
- **Regime B v2 Backbones**:
  - `b_v2_resnet50/20261201_135846`: `pv_clean_test` **98.73%**, `field_test` **73.63%** [71.29, 75.96] (PlantDoc **82.32%**, PlantWild **71.04%**), Macro-F1 **0.7298**, ECE **0.0424**, `other_pool >= 0.9` **6.09%**.
  - `b_v2_efficientnet_v2_s/20261201_131239` (`b_v2_effnet.json`): `pv_clean_test` **99.03%**, `field_test` **75.54%** [73.36, 77.76] (PlantDoc **80.11%**, PlantWild **74.17%**), Macro-F1 **0.7576**, ECE **0.0565 -> 0.0443** ($T = 0.9095$), AUROC **0.6789**, `other_pool >= 0.9` **3.63%**.
  - `b_v2_vit_b_16/20261201_142739`: `pv_clean_test` **98.81%**, `field_test` **74.52%** [72.36, 76.90] (PlantDoc **82.04%**, PlantWild **72.28%**), Macro-F1 **0.7377**, ECE **0.0371**, `other_pool >= 0.9` **6.39%**.
- **Regime B v2 Ensemble (`b_v2_ensemble.json`)**: Simplex weights `[0.2310, 0.3035, 0.4654]`; `pv_clean_test` **99.11%**, `field_test` **77.19%** [74.95, 79.46] (PlantDoc **84.25%**, PlantWild **75.08%**), Macro-F1 **0.7690**, `other_pool >= 0.9` **2.14%** (`10,970` OOD samples). $T = 0.8220$; `field_test` ECE **0.0793 -> 0.0259** (`field_val` `0.0663 -> 0.0311`); Youden-$J$ (`0.7858`) -> **92.08%** acc (`59.34%` cov, `75.95%` unknown rej); Keep-90% (`0.4325`) -> **81.15%** acc (`90.98%` cov); MSP AUROC **0.7469** (`energy_auroc_known_vs_unknown: null`).
- **2x-TTA Ensemble (`b_v2_ensemble_tta.json`)**: `pv_clean_test` **99.11%**, `field_test` **76.94%** [74.68, 79.36] (PlantDoc **84.25%**, PlantWild **74.75%**), Macro-F1 **0.7679**, `other_pool >= 0.9` **1.97%**; $T = 0.8201$, ECE **0.0788 -> 0.0230**; Youden-$J$ (`0.7677`) -> **91.82%** acc (`62.13%` cov, `73.57%` unknown rej); MSP AUROC **0.7465**.
- **Light Mode (`b_v2_light.json`, `EfficientNet-B0`)**: `pv_clean_test` **98.51%**, `field_test` **72.05%** [69.76, 74.42] (PlantDoc **80.66%**, PlantWild **69.47%**), Macro-F1 **0.7145**, $T = 0.8934$, ECE **0.0435 -> 0.0305**, MSP AUROC **0.7040**.
- **EfficientNetV2-S Ablations**:
  - `b_v2_ablation_no_phone.json`: `pv_clean_test` **99.33%**, `field_test` **73.95%** [71.65, 76.23], Macro-F1 **0.7397**, ECE **0.0568 -> 0.0563** ($T = 0.9264$), AUROC **0.6799**.
  - `b_v2_ablation_no_ema_cutmix.json`: `pv_clean_test` **99.33%**, `field_test` **72.17%** [69.66, 74.65], Macro-F1 **0.7209**, ECE **0.0421 -> 0.0434** ($T = 1.0140$), AUROC **0.6759**.

## Completed v2 Improvements & Verification (`dev/v2-improvements`, `34dc907`..`a8bbbe1`)
- **Production Audit (`scripts/audit_production.py` -> `results/stage3/production_audit.json`)**: Confirmed `0.0` transform tensor diff (`Resize((224,224))`), `0..37` index parity across `.pth`/`.onnx`/`unified_classes.yaml`/`ipm_cards.yaml`, `99.03%` `pv_clean_test` Top-1 (`0` confident misclassifications), `0%` perturbation flip rate across 14 crops, and `0/0` gate false rejections/passes after `plant_gate` hardening.
- **Verification Passing**: `ruff check .`, `133` Python tests (`75` in `tests/app/`, `58` in `--ignore=tests/app`), and `frontend/` `tsc --noEmit`, Vitest (`8/8`), and `vite build`.

## Remaining Pending Items (`dev/v2-improvements`)
1. Run `scripts/benchmark_onnx_vs_pytorch.py` locally to record CPU latency speedup.
2. Re-evaluate `logits_*.npy` on AWS EC2 to populate real `energy_auroc_known_vs_unknown` and `energy_fpr95`.
3. Wire S3 checkpoint loading into `Dockerfile`/AWS deployment and tag `v2.0-freeze`.
