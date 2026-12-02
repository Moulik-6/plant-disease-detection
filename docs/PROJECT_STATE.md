# Project State

> Updated: 2026-12-02 | Branch: `main` (`44ad207`) | S3: `s3://plantdoc-checkpoints-results-2026`

## Current Architecture & App Defaults (`app/config.yaml`)
- **Stack**: Python 3.12 (`.venv`; CI Python 3.13), PyTorch 2.5.1, FastAPI + Pydantic v2 (`app/main.py`, `app/pipeline.py`, `app/settings.py`, `app/predictor.py`), SQLite (`app/db.py`), localized vanilla JS/HTML/CSS UI (`app/static/`, `en`/`te`/`hi`).
- **5-Stage Pipeline (`app/pipeline.py`)**: `quality_gate` -> `plant_gate` (HSV/ExG/texture) -> `predictor` + Grad-CAM -> `severity` (HSV/ExG + optional Grad-CAM heuristic proxy) -> `advisory` (38-class active-ingredient IPM cards) + optional `weather` + `plot_id` history / `POST /feedback`.
- **Current `app/config.yaml` Defaults**: Still pinned to v1 (`b_mixed_*`, `results/stage2/calibration/b_ensemble.json`, $T = 0.9078$, `confident >= 0.6782`, `uncertain >= 0.4290`; `light` `b_effnet.json`) until `scripts/build_paper_pack.py --update-config` and S3 checkpoint wiring are applied for v2 deployment.
- **Locked Regime-B v1 Baseline (`docs/results.md`)**: `b_mixed_ensemble_3` achieved `75.6%` `field_test` Top-1 (`99.8%` `pv_clean_test`, Macro-F1 `0.751`, Known-vs-Unknown AUROC `0.762`, CPU fp32 latency `311.9 ms` ensemble / `80.9 ms` light).

## Completed & Synced to S3 (`s3://plantdoc-checkpoints-results-2026`)
- **`data/manifest_v2.csv`**: `75,425` rows (`plantwild_v2_ingest_summary.json`: `11,488` scanned, `897` eval-leakage dropped, `1,651` duplicates dropped).
- **Regime B v2 Backbones**:
  - `b_v2_resnet50/20261201_135846`: `pv_clean_test` `98.73%`, `field_test` `73.63%` (PlantDoc `82.32%`, PlantWild `71.04%`), Macro-F1 `0.7298`, ECE `0.0424`.
  - `b_v2_efficientnet_v2_s/20261201_131239`: `pv_clean_test` `99.03%`, `field_test` `75.54%` (PlantDoc `80.11%`, PlantWild `74.17%`), Macro-F1 `0.7576`, ECE `0.0565`.
  - `b_v2_vit_b_16/20261201_142739`: `pv_clean_test` `98.81%`, `field_test` `74.52%` (PlantDoc `82.04%`, PlantWild `72.28%`), Macro-F1 `0.7377`, ECE `0.0371`.
- **Regime B v2 Ensemble (`b_v2_ensemble`)**: Simplex weights `[0.2310, 0.3035, 0.4654]`; `pv_clean_test` **99.11%**, `field_test` **77.19%** (PlantDoc **84.25%**, PlantWild **75.08%**), Macro-F1 **0.7690**, `other_pool >= 0.9` **2.14%** (`10,970` OOD samples).
- **Calibration (`b_v2_ensemble.json`)**: Temperature scaling `T = 0.8220`; `field_test` ECE `0.0793 -> 0.0259` (`field_val` `0.0663 -> 0.0311`); Youden-$J$ threshold `0.7858` -> `92.08%` accepted accuracy (`59.34%` coverage, `75.95%` unknown rejection); Keep-90% threshold `0.4325` -> `81.15%` accuracy (`90.98%` coverage); MSP AUROC `0.7469`.

## Committed & Pushed on `main` (2026-12-02)
- **Raw-Logit Energy-OOD Fix (`a28bf61`)**:
  - `ml/evaluate.py`: Added `run_inference_with_logits` and saved `logits_<set>.npy`.
  - `ml/analysis/calibrate.py`: Computes negative free energy $-E(x) = T \cdot \text{logsumexp}(\text{logits} / T)$ when raw logits exist, and emits `null` cleanly when absent (replacing the old inverted `0.2531`).
  - `scripts/build_paper_pack.py`: Renders `null` metrics as `--`.
- **CI Workflow Fix (`44ad207`)**: `.github/workflows/ci_docker_paper.yml` moved the AWS credentials check to job-level `env: HAS_AWS_CREDS` and gated AWS/S3 steps with `if: env.HAS_AWS_CREDS == 'true'`.
- **Verification**: `119/119` `pytest` tests passing (including `tests/test_regime_b_v2.py` and `tests/test_paper_pack.py`) + `ruff check .` clean.

## In Progress on AWS
- **`scripts/run_v2_overnight_extra.sh`**: Running in `tmux` session `extra` on `g4dn.xlarge` (`fp16`, 16 GB T4 VRAM, `AUTO_SHUTDOWN=1`, `ntfy` enabled) after `g6.2xlarge` hit `InsufficientInstanceCapacity`.
  - Covers `b_v2_ablation_no_phone`, `b_v2_ablation_no_ema_cutmix`, `b_v2_efficientnet_b0` (+ `b_v2_light` calibration), `--tta` 3-model ensemble eval, and `error_analysis` + Grad-CAM panels.

## Remaining Milestones & Roadmap
1. **Morning (post-EC2 auto-shutdown)**:
   - Confirm EC2 stopped and run `.\scripts\morning_paper_pack.ps1`.
   - Regenerate `results/stage3/b_v2_ensemble.json` via `ml/analysis/calibrate.py` (CPU-only on `probs_*.npy` to set `energy_auroc_known_vs_unknown: null`, or optional ~10-min EC2 GPU re-eval of member runs to emit `logits_*.npy` for true Energy OOD), sync JSON to S3, and rebuild paper pack.
2. **Dec 2–5 (Research Paper)**:
   - Draft and submit AgriScan v2 paper; position detailed farmer IPM/ICAR advisories, grounded multilingual RAG-QA, and voice support as post-freeze Future Work.
3. **Dec 6–12 (`v2.0-freeze` & Deployment)**:
   - Wire S3 checkpoint loading into `Dockerfile`/app, deploy on AWS (`t3.medium` or ECS Express Mode; skip App Runner as closed to new customers), verify mobile scans, clean up unused EC2/EBS snapshots, and tag `v2.0-freeze`.
