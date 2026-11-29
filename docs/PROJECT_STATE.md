# Project State

> Updated: 2026-11-29 | Branch: `main` (Step 1A: packaging, lint & CI)

## Current Architecture & Defaults (`app/config.yaml`)
- **Stack**: Python 3.12 (`.venv`), PyTorch 2.5.1, FastAPI (`app/main.py`, `app/predictor.py`, `app/plant_gate.py`), SQLite (`app/db.py`), localized vanilla JS/HTML/CSS UI (`app/static/`, `en`/`te`/`hi`).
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
- **Restructure Step 1A**: Added unified `pyproject.toml` (`agriscan`, `pytest`, `ruff`), cleaned safe `ruff` lint across `app`/`ml`/`tests`, and added CPU GitHub Actions CI (`.github/workflows/ci.yml`).
- **Verification**: `ruff check app ml tests` clean (`0` errors); `58/58` tests passing (`26` in `tests/app/` + `32` in `--ignore=tests/app`).

## Next Planned Milestones (Target code/model freeze: 2026-12-12)
1. **Production repo restructure (remaining)**: Typed configuration and decoupled inference pipeline (`pyproject.toml`, `ruff`, and CI completed in Step 1A).
2. **Regime B v2 training sprint (AWS)**: 40–45 epochs, EMA, light CutMix, phone-camera augmentations, and deduplicated PlantWild v2.
3. **Final delivery**: Project report, presentation slides, final EC2 deployment, and viva preparation.
