# Project State

> Updated: 2026-12-18 | Branch: `main` (clean post-`c6717c0`) | S3: `s3://plantdoc-checkpoints-results-2026`

## Current Architecture & App Stack
- **Backend (`app/`)**: Python 3.12 (`.venv`; CI Python 3.12/3.13), PyTorch 2.5.1, FastAPI + Pydantic v2 (`app/main.py`, `app/pipeline.py`, `app/settings.py`, `app/predictor.py`), SQLite (`app/db.py`), ONNX Runtime 1.32.0 (`APP_BACKEND=pytorch|onnx`, `APP_ORT_ALLOW_SPINNING=0`).
- **5-Stage `app/` Pipeline**: `quality_gate` -> `plant_gate` (HSV/ExG/texture + flat-foliage UI guard) -> `predictor` (auto-loaded calibration `"weights"`, optional `crop` filter, crop-sum ambiguity guardrail returning `crop_filter` / `needs_crop_confirmation` / `candidate_crops`) + Grad-CAM -> `severity` (HSV/ExG + optional Grad-CAM heuristic proxy) -> `advisory` (38-class active-ingredient IPM cards) + optional `weather` + `plot_id` history / `POST /feedback`.
- **Frontend (`frontend/`)**: React 19 + TypeScript + TanStack Start + Vite 8 + Tailwind CSS v4 on `http://localhost:8080`, wired to FastAPI (`http://127.0.0.1:8000` via `VITE_API_BASE_URL` / `APP_CORS_ORIGINS`), 14-crop selector + interactive crop confirmation (`en`/`te`/`hi`). `app/static/` remains as fallback UI.
- **Serving & Infra Configs**: `app/config.yaml` defaults to Stage-III `b_v2` ensemble (`b_v2_resnet50`, `b_v2_efficientnet_v2_s`, `b_v2_vit_b_16`, `w3 = [0.2310, 0.3035, 0.4654]`, `results/stage3/b_v2_ensemble.json`, $T = 0.8220$, `confident >= 0.7858`, `uncertain >= 0.4325`, `ort_allow_spinning: false`), with `light_checkpoints` = `b_v2_efficientnet_v2_s` / `results/stage3/b_v2_effnet.json` ($T = 0.9095$). `Dockerfile` copies `results/stage3/*.json`; `.env.example`, `.dockerignore`, and `.gitignore` (ignoring `.agents/`) are synced.

## Verified Ground-Truth Metrics (`results/*.json`)
- **Dataset (`revision_v15_part1.json`, `manifest_v2.csv`)**: `75,425` rows / `72,186` clusters (`3,239` merged) — PV `54,305` (`pv_clean_test` `1,342`, `pv_test` `8,301`), field `10,150` (`7,099/1,477/1,574`), `other_pool` `10,970` (`5,469` `unknown_val` + `5,501` `unknown_test`: `4,086` far + `1,415` near).
- **Stage-III `b_v2` Simplex `w3` (`b_v2_ensemble.json`, `revision_r4_audit.json`, `revision_r6_micro.json`)**: `field_test` (`1,574`) Top-1 **77.19%** [74.95, 79.46] (PlantDoc **83.98%**, PlantWild **75.17%**), Macro-F1 **0.7693**, ECE **0.0793 -> 0.0259**, `pv_clean_test` **99.03%** (`1,329/1,342`, McNemar $p=0.000488$ vs Stage-I `99.93%`), full `pv_test` **99.42%**. `b_v2_light` (`EfficientNet-B0`, `b_v2_light.json`): `72.05%` `field_test`, `98.51%` `pv_clean_test`, Macro-F1 `0.7145`.
- **Energy OOD & Dual Gate (`revision_r4_audit.json`, `revision_r5_micro.json`, `revision_r2_audit.json`)**: Energy AUROC **0.7857** (PlantWild-ID) / **0.7952** (mixed-ID, `68.50%` FPR95 vs MSP `0.7469` / `79.66%`). Dual Gate (`MSP >= 0.4325` & `Energy >= 4.0256`): **47.92%** `unknown_test` rejection (**52.08%** pass-through = `24.05%` conf + `28.03%` unc) at **87.36%** ID cov / **82.55%** ID acc.
- **8-Crop Conditioning & Guardrail (`revision_r4_audit.json`)**: Auto **74.25%** -> Oracle **81.87%** (`97/123` recovered); guardrail achieves **81.08%** (uniform @10%) and **81.01%** (`field_val`-confusion @10%).
- **P-Core CPU FP32 ONNX (`revision_r4_audit.json`, `revision_r6_micro.json`, `production_audit.json`)**: `spin=0` (`0x0F`, `intra_op=4`): `3-Model` **371.38 ms** (**1.34x** vs PT `497.69 ms`, `6.77e-7` parity / 0 flips), `2-CNN` **108.44 ms** (`1.92x`), `Eff+ViT` **318.49 ms** (`1.17x`), `ViT QUInt8` **207.46 ms**; `3-Model spin=1` regresses to `1,413.36 ms`.
- **Manuscripts & Licensing**: `v27` IEEEtran (`verify_paper_v27_report.json` 10/10 PASS) backed up externally; PlantVillage (`CC0 1.0`), PlantDoc (`CC BY 4.0`), PlantWild v1 (`CC BY-NC-ND 4.0` — code, configs, and `manifest_v2.csv` only).

## Remaining Pending Items
1. Overleaf `<= 8`-page compile check for externally backed-up `ieee_overleaf_project-v27.zip`.
2. Wire S3 checkpoint sync into AWS/ECS/EC2 Docker deployment and push `main` (`git push origin main`).
3. Prospective mobile field trial ($N \ge 300$) and `ICCNOVA 2027` decision (`2026-12-30`).
