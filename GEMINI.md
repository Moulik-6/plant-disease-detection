# Workspace Instructions (AgriScan / Plant Disease Detection)

## Project Overview
- **Project**: AgriScan — 38-class PlantVillage / PlantDoc / PlantWild plant disease screening and differential diagnosis system.
- **Models**: Stage-III Regime-B v2 3-model ensemble (`resnet50` + `efficientnet_v2_s` + `vit_b_16`, simplex-weighted + temperature-scaled `results/stage3/b_v2_ensemble.json`; `77.19%` `field_test` Top-1, `99.11%` `pv_clean_test`, Macro-F1 `0.7690`), `b_v2_ensemble_tta` (`76.94%` `field_test`), and `APP_MODE=light` (`b_v2_light` `efficientnet_b0`, `72.05%` `field_test`; `app/config.yaml` currently still defaults to v1 `b_mixed_*` until `v2.0-freeze`).
- **Stack**: FastAPI + Pydantic v2 (`app/`), SQLite diagnosis history & feedback (`app/db.py`), React/TypeScript/Vite/Tailwind frontend (`frontend/` on `http://localhost:8080`, `en`/`te`/`hi` in `frontend/src/lib/i18n.ts`), plus legacy/fallback vanilla JS UI (`app/static/`, `app/static/strings.json`).
- **5-Stage `app/` Pipeline**: `quality_gate` (`app/quality_gate.py`) -> `plant_gate` (`app/plant_gate.py`) -> `predictor` + Grad-CAM (`app/predictor.py`) -> `severity` (`app/severity.py`) -> `advisory` (`app/advisory.py`) + optional `weather` (`app/weather.py`) + `plot_id` history / `POST /feedback`.
- **ML, Packaging & CI Pointers**: `ml/train.py`, `ml/evaluate.py`, `ml/analysis/calibrate.py`, `scripts/build_paper_pack.py`, `scripts/morning_paper_pack.ps1`, `download_weights.ps1` (fetches Stage-III `b_v2` weights from GitHub Release `v1.0-weights`), `start_agriscan.ps1` (standard one-click backend + frontend launcher), `.github/workflows/ci_docker_paper.yml`, S3 bucket `s3://plantdoc-checkpoints-results-2026`.

## Active Timeline & Status (as of 2026-12-04)
- **Completed — Stage-III Regime B v2 & Overnight Extras**: `b_v2` ensemble, `b_v2_ensemble_tta`, `b_v2_light`, ablations (`no_phone`, `no_ema_cutmix`), and `error_analysis` synced locally under `results/stage3/` and `runs/`.
- **Completed — React Frontend (`frontend/`)**: CORS/API integration (`agriscan-api.ts`), Top-3 differential crop/condition labels (`ResultCard.tsx`), Grad-CAM comparison viewer (`GradCamViewer.tsx`), full IPM field advisory card (`AdvisoryCard.tsx`), green-leaf `favicon.svg`, and standalone Vite + TanStack Start config.
- **Paper Pack & Submission (2026-12-04–2026-12-05)**: Rebuild paper pack from `results/stage3/` and submit AgriScan v2 paper.
- **Deployment & `v2.0-freeze` (2026-12-06–2026-12-12)**: Update `app/config.yaml` defaults to `b_v2`, wire S3 checkpoint loading into `Dockerfile`/app, deploy backend + `frontend/` on AWS (`t3.medium` or ECS Express Mode), verify mobile scans, tag `v2.0-freeze`.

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
