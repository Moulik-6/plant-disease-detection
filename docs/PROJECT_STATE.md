# Project State

> Updated: 2026-12-22 | Branch: `main` (post-`5d8a3c2`, Stage B4 local integration) | S3: `s3://plantdoc-checkpoints-results-2026`

## Current Architecture & App Stack
- **Backend (`app/`)**: Python 3.12 (`.venv`), FastAPI `0.165.0` + Pydantic v2 (`app/main.py`, `app/pipeline.py`, `app/settings.py`, `app/predictor.py`, `app/ood.py`), SQLite (`app/db.py`), ONNX Runtime `1.32.0` (`torch` lazy-imported so pure-ONNX CPU serving runs with zero PyTorch DLL dependency).
- **v3 102-Class Serving Defaults (`app/config.yaml`, `app/config.v2.yaml` preserved)**:
  - `backend: "onnx"`, `runs/onnx_3fam_v3/` (`effnetv2_s_fp32.onnx` `384px`, `dinov2_vitb14_int8.onnx` `392px`, `bioclip2_vitl14_int8.onnx` `224px`, `class_map.json`), equal weights `[0.333333, 0.333333, 0.333334]`, `ensemble_fusion: "geometric"`, `preprocess_mode: "crop"` (`Resize(int(S*256/224)) + CenterCrop(S)` + CLIP norm for BioCLIP 2 / ImageNet norm for EffNetV2-S & DINOv2).
  - **OOD Gate**: `ood_method: "neg_entropy"` (`linear_mean_negative_entropy` from `results/v3_ensemble_eval.json`, `id_cov_90` threshold `-2.179649` -> `66.89%` OOD rejection at `89.99%` ID coverage).
  - **ORT CPU Threading**: `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, `session.intra_op.allow_spinning=0`, `ort_intra_op_num_threads=4`, `ort_inter_op_num_threads=1`.
  - **Grad-CAM in ONNX-only mode**: `include_gradcam=true` without local `.pth` checkpoints gracefully returns `gradcam_image=None`, `gradcam_available=false`, and `gradcam_note`.
- **5-Stage `app/` Pipeline**: `quality_gate` -> `plant_gate` -> `predictor` (`102` classes / `27` crops, optional `crop` filter + ambiguity guardrail) -> `severity` (heuristic HSV/ExG proxy) -> `advisory` (102-class active-ingredient IPM cards in `en`/`te`/`hi` via `ipm_cards*.yaml`) + Open-Meteo `weather` + `plot_id` history / `POST /feedback`.
- **Frontend (`frontend/`)**: React 19 + TypeScript + TanStack Start SPA (`dist/client/index.html`) + Vite 8 + Tailwind CSS v4, localized `en`/`te`/`hi` across all 27 crops and 58 conditions in `frontend/src/lib/i18n.ts`, dynamic `/classes` crop dropdown sync (`CROPS` fallback), and Neg-Entropy OOD diagnostics.

## Verified Ground-Truth Metrics (`results/*.json`)
- **Manifest v3 (`results/manifest_v3_audit.json`, `data/manifest_v3.csv`)**: `93,310` rows across `102` classes (`field_train=22,686`, `field_val=3,559`, `field_test=4,697`, `pv_train=37,898`, `pv_val=8,106`, `pv_test=8,301`, `other_pool=8,063`), `all_assertions_passed: true`.
- **Stage B3 Ensemble (`results/v3_ensemble_eval.json`, `field_test` `n=4,697`)**: EffNetV2-S `83.65%` (`0.7950` F1), DINOv2 `85.16%` (`0.8126` F1), BioCLIP 2 `80.14%` (`0.7729` F1), **3-Family Geometric Mean `87.06%` Top-1 / `0.8393` Macro-F1**; legacy 38-class subset `79.22%` (102-head) / `81.64%` (restricted 38-head); OOD `linear_mean_neg_entropy` AUROC **`0.8671`** (`4,697` ID vs `8,063` OOD).
- **Stage B3 ONNX Parity (`results/v3_onnx_parity.json`, `n=4,697`, `479.58 MB`)**: ORT Top-1 **`86.46%`** (`-0.60 pp` vs PT `87.06%`), Macro-F1 **`0.8342`**, agreement **`96.53%`** (EffNetV2-S FP32 `94.41 ms`, DINOv2 INT8 `597.09 ms`, BioCLIP 2 INT8 `562.98 ms`).
- **Stage B4 & CI / Codebase Sweep Verification**:
  - `app/settings.py`, `scripts/audit_production.py`, `Dockerfile`, `.github/workflows/ci_docker_paper.yml` (`102` classes), `.env.example`, `pyproject.toml`, `app/schemas.py`, and all active docs updated cleanly for v3 ONNX serving + legacy v2 test compatibility.
  - `.\.venv\Scripts\python.exe -m ruff check .` (`0` errors), `ml/configs/` + `ml/legacy/` AST path check (`37/37` exist), `frontend/` (`tsc --noEmit` exit `0`, `12/12` Vitest, `vite build` SPA OK), and `22/22` torch-free/ONNX pytest tests passed (note: Windows Application Control on this host blocks `torch._C`, so PyTorch-dependent test modules cannot run locally).

## Pending Items
1. Commit & push the Stage B4 + CI fixes + doc sweep changes when ready to verify green Linux CI across all PyTorch & Docker smoke suites.
2. Optional AWS CPU / Lightsail deployment of `app/` + `runs/onnx_3fam_v3/` + `frontend/dist/client`.
