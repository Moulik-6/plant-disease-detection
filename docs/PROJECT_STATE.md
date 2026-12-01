# Project State

> Updated: 2026-12-01 | Branch: `main` (App Batches 1–3 Complete; Regime B v2 AWS Sprint Active)

## Current Architecture & Defaults (`app/config.yaml`)
- **Stack**: Python 3.12 (`.venv`), PyTorch 2.5.1, FastAPI (`app/main.py`, `app/pipeline.py`, `app/settings.py`, `app/predictor.py`), SQLite (`app/db.py`), localized vanilla JS/HTML/CSS UI (`app/static/`, `en`/`te`/`hi`).
- **5-Stage Real-World Pipeline (`app/pipeline.py`)**:
  1. `quality_gate` (`app/quality_gate.py`): brightness, clipping & Laplacian blur check (`poor_quality` + `retake_tip`).
  2. `plant_gate` (`app/plant_gate.py`): HSV + normalized ExG + texture pre-check (`not_a_plant` short-circuit).
  3. `predictor` (`app/predictor.py`): calibrated ensemble/light inference + optional Grad-CAM saliency map.
  4. `severity` (`app/severity.py`): HSV/ExG + optional Grad-CAM severity proxy (`healthy`/`mild`/`moderate`/`severe`/`unknown`).
  5. `advisory` (`app/advisory.py`) + optional `weather` (`app/weather.py`) + `plot_id` history / `POST /feedback`.
- **Default (`ensemble`)**: Regime-B v1 3-model ensemble (`b_mixed_resnet50`, `b_mixed_efficientnet_v2_s`, `b_mixed_vit_b_16`), calibration `results/stage2/calibration/b_ensemble.json` ($T = 0.9078$, `confident >= 0.6782`, `uncertain >= 0.4290`).
- **Light (`APP_MODE=light`)**: Single `b_mixed_efficientnet_v2_s`, `results/stage2/calibration/b_effnet.json` ($T = 1.0675$, `confident >= 0.8042`, `uncertain >= 0.5024`).

## Locked Regime-B v1 Benchmarks (`docs/results.md`)
- **3-Model Ensemble (`b_mixed_ensemble_3`)**: `75.6%` `field_test` Top-1 (`[73.2, 78.0]`, 1,574 imgs; PlantDoc `82.9%`, PlantWild `73.4%`), `99.8%` `pv_clean_test`, Macro-F1 `0.751`.
- **Calibration & Open-Set Rejection (`field_val -> field_test` + `unknown_test`)**: ECE `0.049 -> 0.027` after $T = 0.9078$, Known-vs-Unknown AUROC `0.762`.
- **Selective Accuracy (`field_test`)**: `87.6%` at `69.2%` coverage (`th = 0.6782`, Youden's $J$); `80.4%` at `90.7%` coverage (`th = 0.4290`); `91.5%` at `53.2%` coverage (`th = 0.8248`, `83.7%` unknown rejection).
- **CPU Latency (i5-1240P, 4 threads, fp32)**: `80.9 ms` (`light`), `311.9 ms` (3-model ensemble).

## Regime B v2 & PlantWild v2 Status
- **PlantWild v2 Audit (`ml/data/ingest_plantwild_v2.py`)**: `11,488` scanned, `2,548` mapped, `1` exact drop, `897` eval leakage blocked, `1,650` train duplicates dropped, `0` new rows added to `manifest_v2.csv`.
- **AWS Training Sprint**: `b_v2_efficientnet_v2_s` finished on AWS (`runs/b_v2_efficientnet_v2_s/20261201_131239`, early-stopped at epoch 17, `field_val_acc=0.7041`, `field_val_macro_f1=0.6954`).
- **Queued on AWS (`run_v2_rest.sh`)**: `b_v2_resnet50`, `b_v2_vit_b_16`, ensemble eval, and simplex/Energy-OOD calibration (`ml/analysis/calibrate.py --optimize-weights`).

## Completed Milestones
- **`e3e364e`–`78f8958`**: Cleaned repo/merge boundaries; hardened FastAPI (`503` unloaded guards, MIME validation, CORS); added HSV/ExG Non-Plant Gatekeeper (`app/plant_gate.py`).
- **`017e999`–`38e7836` (Restructure 1A–1B)**: Unified `pyproject.toml`, `ruff` cleanup, GitHub Actions CPU CI, Pydantic v2 `AppSettings` (`app/settings.py`), decoupled `DiagnosisPipeline`, weighted ensemble + 2x TTA (`tta: false`).
- **`e366e98` (Step 2A) + Step 2B**: `ModelEMA`, CutMix, phone-camera augmentations, 40-epoch `b_v2_*` configs, simplex ensemble weights + Energy OOD scoring, deduplicated PlantWild v2 ingestion (`manifest_v2.csv`).
- **Local `app/` Batches 1–3**: Quality Gate (`app/quality_gate.py`), Severity Proxy (`app/severity.py`), 38-class IPM cards (`app/knowledge/ipm_cards.yaml`, `app/advisory.py`), Open-Meteo spray-window guard (`app/weather.py`), SQLite `plot_id` migration + `POST /feedback` + `feedback_queue.jsonl`, localized `en`/`te`/`hi` UI (`app/static/`).
- **Verification**: `ruff check .` clean (`0` errors); `110/110` `pytest` tests passing; `TestClient` `/health` + `/classes` smoke checks verified (`200 ok` with v1 checkpoints, `503` on missing checkpoints).

## Next Planned Milestones
1. **Regime B v2 completion (AWS)**: Finish `b_v2_resnet50` + `b_v2_vit_b_16`, run ensemble eval + simplex/Energy-OOD calibration, and freeze weights.
2. **Research paper (Target: 2026-12-05)**: Compile v1/v2 metrics, calibration plots, error analysis, and write paper draft.
3. **Production freeze & delivery (Target: 2026-12-12)**: Cut `v2.0-freeze` with updated v2 checkpoints/calibration, final EC2 deployment, slides, and viva prep.
