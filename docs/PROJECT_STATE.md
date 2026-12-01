# Project State

> Updated: 2026-12-01 | Branch: `main` (Real-World Decision-Support Backend & UI Complete)

## Current Architecture & Defaults (`app/config.yaml`)
- **Stack**: Python 3.12 (`.venv`), PyTorch 2.5.1, FastAPI (`app/main.py`, `app/pipeline.py`, `app/settings.py`, `app/predictor.py`, `app/quality_gate.py`, `app/plant_gate.py`, `app/severity.py`, `app/advisory.py`, `app/weather.py`), SQLite (`app/db.py`), localized vanilla JS/HTML/CSS UI (`app/static/`, `en`/`te`/`hi`).
- **Default (`ensemble`)**: Regime-B 3-model ensemble (`b_mixed_resnet50`, `b_mixed_efficientnet_v2_s`, `b_mixed_vit_b_16`), calibration `results/stage2/calibration/b_ensemble.json` ($T = 0.9078$, `confident >= 0.6782`, `uncertain >= 0.4290`).
- **Light (`APP_MODE=light`)**: Single `b_mixed_efficientnet_v2_s`, `results/stage2/calibration/b_effnet.json` ($T = 1.0675$, `confident >= 0.8042`, `uncertain >= 0.5024`).

## Locked Regime-B v1 Benchmarks (`docs/results.md`)
- **3-Model Ensemble (`b_mixed_ensemble_3`)**: `75.6%` `field_test` Top-1 (`[73.2, 78.0]`, 1,574 imgs; PlantDoc `82.9%`, PlantWild `73.4%`), `99.8%` `pv_clean_test`, Macro-F1 `0.751`.
- **Calibration & Open-Set Rejection (`field_val -> field_test` + `unknown_test`)**: ECE `0.049 -> 0.027` after $T = 0.9078$, Known-vs-Unknown AUROC `0.762`.
- **Selective Accuracy (`field_test`)**: `87.6%` at `69.2%` coverage (`th = 0.6782`, Youden's $J$); `80.4%` at `90.7%` coverage (`th = 0.4290`); `91.5%` at `53.2%` coverage (`th = 0.8248`, `83.7%` unknown rejection).
- **CPU Latency (i5-1240P, 4 threads, fp32)**: `80.9 ms` (`light`), `311.9 ms` (3-model ensemble).

## Completed Milestones
- **`e3e364e`**: Cleaned scratch dirs & merged branches; fixed `eval_plantdoc.py` / `leakage_check.py` / `FusionModel` resume boundary; ignored `*.db` / `*.sqlite3`.
- **`2043935`**: Hardened FastAPI (`503` unloaded-model guards, configurable CORS, MIME-verified upload extensions) & UI (XSS-safe DOM, no duplicate `"Healthy"`, Grad-CAM request toggle).
- **`d28a725` + `78f8958`**: Added configurable HSV + normalized Excess Green ($ExG = 2g - r - b$) + texture Non-Plant Gatekeeper (`app/plant_gate.py`) returning `status: "not_a_plant"` while skipping ensemble inference, SQLite logging, and upload storage; localized `not_a_plant` UI handling.
- **`017e999` (Restructure Step 1A)**: Added unified `pyproject.toml` (`agriscan`, `pytest`, `ruff`), cleaned safe `ruff` lint across `app`/`ml`/`tests`, and added CPU GitHub Actions CI (`.github/workflows/ci.yml`).
- **`20a6814` + `38e7836` (Restructure Step 1B complete)**: Added Pydantic v2 settings validation (`app/settings.py`), decoupled `DiagnosisPipeline` (`app/pipeline.py`) + single structured JSON `/predict` logs, weighted ensemble + 2x TTA (`tta: false` default), and CI env isolation.
- **`e366e98` (Step 2A)**: Added `ModelEMA` (`ml/train.py`), light CutMix (`alpha: 0.4, prob: 0.3`), phone-camera training augmentations (`ml/src/datasets.py`), 40-epoch `b_v2_*` configs, simplex ensemble weight optimization (`--optimize-weights`), and Energy OOD scoring (`ml/analysis/calibrate.py`).
- **Step 2B (PlantWild v2 ingestion & manifest wiring)**: Added `ml/data/ingest_plantwild_v2.py` for SHA256 + 64-bit pHash deduplicated ingestion strictly into `field_train` (skipping unmapped classes, tracking missing existing files without crashing), registered `plantwild_v2` in `ml/src/datasets.py`, and wired `b_v2_*` configs to `data/manifest_v2.csv`.
- **Stage 1 & Stage 3 Decision-Support (`quality_gate` + `severity`)**: Added `app/quality_gate.py` (`QualityGateSettings`, `enabled: true`, `poor_quality` short-circuit with `retake_tip`) and `app/severity.py` (HSV/ExG + optional Grad-CAM severity proxy) wired into `DiagnosisPipeline`, `PredictionResponse`, and structured `/predict` logs.
- **Stage 4 IPM Advisory, Weather Guard & Feedback (`advisory` + `weather` + `db`)**: Added 38-class `app/knowledge/ipm_cards.yaml` + `app/advisory.py` (severity/confidence-gated IPM & safe triage), `app/weather.py` (Open-Meteo spray-window & 48h humidity risk with graceful fallback), `plot_id` history migration/filtering, and `POST /feedback` (SQLite + `feedback_queue.jsonl`).
- **Decision-Support UI (`app/static/`)**: Added optional `plot_id` & geolocation weather toggle, `poor_quality` retake banner, severity badge, weather spray-window banner, grounded IPM/triage advisory blocks, feedback widget (`POST /feedback`), and `plot_id` history filter localized across `en`/`te`/`hi` with XSS-safe DOM updates.
- **Verification**: `ruff check app/ tests/` clean (`0` errors); `110/110` tests passing (`68` in `tests/app/` + `42` ML/regression tests).

## Next Planned Milestones (Target code/model freeze: 2026-12-12)
1. **Regime B v2 training sprint (AWS)**: Run `b_v2_*` 40-epoch training with deduplicated PlantWild v2, calibrate with `--optimize-weights`, and freeze weights.
2. **Final delivery**: Project report, presentation slides, final EC2 deployment, and viva preparation.
