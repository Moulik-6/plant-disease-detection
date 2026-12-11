# Workspace Instructions (AgriScan / Plant Disease Detection)

## Project Overview
- **Project**: AgriScan — 38-class PlantVillage / PlantDoc / PlantWild plant disease screening and differential diagnosis system.
- **Branch Workflow**: `main` stays demo-ready (`v1.0-paper` baseline); active v2 improvements live on `dev/v2-improvements`.
- **Models & Serving Defaults**: Stage-III Regime-B v2 3-model ensemble (`resnet50` + `efficientnet_v2_s` + `vit_b_16`, simplex weights `[0.2310, 0.3035, 0.4654]`, `results/stage3/b_v2_ensemble.json`; `77.19%` `field_test` Top-1, `99.11%` `pv_clean_test`, Macro-F1 `0.7690`), `b_v2_ensemble_tta` (`76.94%` `field_test`), and `APP_MODE=light` (`b_v2_light` `efficientnet_b0`, `72.05%` `field_test`). `app/config.yaml` defaults are promoted to Stage-III `b_v2` (`T = 0.8220`, `confident >= 0.7858`, `uncertain >= 0.4325`), `app/predictor.py` auto-loads calibration `"weights"` unless `APP_WEIGHTS` or explicit `weights` are passed, `APP_BACKEND=pytorch|onnx` selects runtime, and `/health` exposes `weights` and `backend`.
- **Stack**: FastAPI + Pydantic v2 (`app/`), SQLite diagnosis history & feedback (`app/db.py`), React/TypeScript/Vite/Tailwind frontend (`frontend/` on `http://localhost:8080`, `en`/`te`/`hi` in `frontend/src/lib/i18n.ts`), plus legacy/fallback vanilla JS UI (`app/static/`, `app/static/strings.json`).
- **5-Stage `app/` Pipeline**: `quality_gate` (`app/quality_gate.py`) -> `plant_gate` (`app/plant_gate.py`, HSV/ExG/texture + flat-green-UI guard) -> `predictor` (`app/predictor.py`, optional `crop` filter across `auto` + 14 crops, hierarchical crop-sum ambiguity guardrail, `needs_crop_confirmation`, `candidate_crops`) + Grad-CAM -> `severity` (`app/severity.py`) -> `advisory` (`app/advisory.py`) + optional `weather` (`app/weather.py`) + `plot_id` history / `POST /feedback`.
- **ML, Packaging & CI Pointers**: `ml/train.py`, `ml/evaluate.py`, `ml/analysis/calibrate.py` (`torch.logsumexp` energy OOD scoring + `energy_fpr95`), `scripts/export_onnx.py`, `scripts/benchmark_onnx_vs_pytorch.py`, `scripts/audit_production.py` (`results/stage3/production_audit.json`), `scripts/build_paper_pack.py`, `scripts/morning_paper_pack.ps1`, `download_weights.ps1`, `start_agriscan.ps1` (passes `APP_CHECKPOINTS`, `APP_WEIGHTS`, `APP_CALIBRATION`), `.github/workflows/ci_docker_paper.yml`, S3 bucket `s3://plantdoc-checkpoints-results-2026`.

## Active Timeline & Status (as of 2026-12-10, `dev/v2-improvements`)
- **Completed — Stage-III Regime B v2 & v2 Serving Upgrades (`34dc907`..`a8bbbe1`)**: `b_v2` ensemble/TTA/light/ablations synced under `results/stage3/` and `runs/`; `torch.logsumexp` energy OOD scoring + `energy_fpr95` added to `ml/analysis/calibrate.py`; ONNX export/benchmark/backend (`APP_BACKEND=onnx`) added; `app/config.yaml` and `start_agriscan.ps1` promoted to Stage-III `b_v2`; calibration weight auto-loading, crop-conditioned inference (`POST /predict` `crop` parameter + crop-sum guardrail), hardened `plant_gate`, React crop selector + confirmation UI (`en`/`te`/`hi`), and `scripts/audit_production.py` (`results/stage3/production_audit.json`) completed.
- **Verified Passing Checks**: `.\.venv\Scripts\python.exe -m ruff check .`; `133` Python tests (`75` in `tests/app/`, `58` in `--ignore=tests/app`); frontend `npx tsc --noEmit`, Vitest (`8/8`), and `npm.cmd run build`.
- **Pending on `dev/v2-improvements`**: (a) run `scripts/benchmark_onnx_vs_pytorch.py` locally to record CPU latency speedup; (b) re-evaluate `logits_*.npy` on AWS EC2 to populate real `energy_auroc_known_vs_unknown` and `energy_fpr95`; (c) wire S3 checkpoint loading into `Dockerfile`/AWS deployment and tag `v2.0-freeze`.

## Session Memory Rule
- Before starting any non-trivial task, read `docs/PROJECT_STATE.md`.
- After completing a milestone, update `docs/PROJECT_STATE.md` (keep it strictly under 100 lines, capturing current verified state only).

## Guardrails & Quality Gates
- **IPM Knowledge Base**: `app/knowledge/ipm_cards.yaml` must cover all 38 canonical classes using active-ingredient names only (never fabricate chemical dosages or brand rates).
- **Severity Proxy**: `app/severity.py` is an HSV/ExG + optional Grad-CAM heuristic proxy, not pixel-segmented ground truth — always keep that framing in responses and docs.
- **Pre-commit Verification**: Keep `.\.venv\Scripts\python.exe -m ruff check .` and full `pytest` green before commits, plus `frontend/` typecheck/tests/build when editing `frontend/`.
- **Test Integrity**: Never weaken or delete existing test assertions to make a failing test pass; always fix the root cause.

## Environment & Verification (Windows PowerShell)
- Always run Python unbuffered via the workspace virtualenv: `.\.venv\Scripts\python.exe -u`.
- Run API/FastAPI tests outside the terminal sandbox (due to Starlette `TestClient` loopback socketpair behavior on Windows):
  `.\.venv\Scripts\python.exe -u -m pytest tests/app/ -v`
- Run ML, calibration, and regression tests inside the sandbox:
  `.\.venv\Scripts\python.exe -u -m pytest --ignore=tests/app -v`
- Run full Python suite + lint:
  `.\.venv\Scripts\python.exe -m ruff check .`
  `.\.venv\Scripts\python.exe -u -m pytest tests/ -v`
- Run frontend checks (`frontend/`):
  `cd frontend; npx tsc --noEmit; npm.cmd test; npm.cmd run build`

## Protected Paths & Git Hygiene
- Never modify or delete `runs/`, `results/stage2/error_analysis/`, or locked evaluation splits (`field_test`, `pv_clean_test`).
- Never stage or commit `runs/`, `data/`, `.venv/`, `app.db`, `*.db`, `*.sqlite3`, `*.pth`, `*.npy`, or untracked figure PNGs.
- Do NOT commit or push changes unless explicitly requested by the user.

## Execution Discipline
- For multi-file changes, present a concise plan and ask before proceeding if requirements are ambiguous; keep diffs minimal and scoped strictly to requested files.
- Avoid scanning `ml/legacy/`, `ml/visualizations/`, or `results/` unless explicitly requested.
- Keep frontend DOM updates XSS-safe (`textContent` / `createElement` in `app/static/`, React JSX escaping in `frontend/`) and localize all user-facing UI strings across `en`, `te`, and `hi` in `frontend/src/lib/i18n.ts` and `app/static/strings.json`.
