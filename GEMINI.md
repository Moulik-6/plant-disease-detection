# Workspace Instructions (AgriScan / Plant Disease Detection)

## Project Overview
- **Project**: AgriScan — 38-class PlantVillage / PlantDoc / PlantWild plant disease screening and differential diagnosis system.
- **Models**: Regime-B 3-model ensemble (`resnet50` + `efficientnet_v2_s` + `vit_b_16`, simplex-weighted + temperature-scaled; v2 trained on `data/manifest_v2.csv`) plus `APP_MODE=light` (`efficientnet_v2_s` / `b_v2_light` `efficientnet_b0` baseline).
- **Stack**: FastAPI + Pydantic v2 (`app/`), SQLite diagnosis history & feedback (`app/db.py`), localized vanilla JS/HTML/CSS UI (`app/static/`, `en`/`te`/`hi`).
- **5-Stage `app/` Pipeline**: `quality_gate` (`app/quality_gate.py`) -> `plant_gate` (`app/plant_gate.py`) -> `predictor` + Grad-CAM (`app/predictor.py`) -> `severity` (`app/severity.py`) -> `advisory` (`app/advisory.py`) + optional `weather` (`app/weather.py`) + `plot_id` history / `POST /feedback`.
- **ML, Packaging & CI Pointers**: `ml/train.py`, `ml/evaluate.py`, `ml/analysis/calibrate.py`, `scripts/build_paper_pack.py`, `scripts/morning_paper_pack.ps1`, `.github/workflows/ci_docker_paper.yml`, S3 bucket `s3://plantdoc-checkpoints-results-2026`.

## Active Timeline (as of 2026-12-02)
- **Regime B v2 (AWS)**: Primary 3-model ensemble & calibration synced to S3; overnight ablations, `--tta`, and Grad-CAMs (`scripts/run_v2_overnight_extra.sh`) running on `g4dn.xlarge` (`AUTO_SHUTDOWN=1`).
- **Paper Pack & Submission (2026-12-02–2026-12-05)**: Morning S3 sync (`.\scripts\morning_paper_pack.ps1`), regenerate `b_v2_ensemble.json`, rebuild paper pack, draft & submit AgriScan v2 paper.
- **Deployment & `v2.0-freeze` (2026-12-06–2026-12-12)**: Wire S3 checkpoint loading into `Dockerfile`/app, deploy on AWS (`t3.medium` or ECS Express Mode), verify mobile scans, tag `v2.0-freeze`.

## Session Memory Rule
- Before starting any non-trivial task, read `docs/PROJECT_STATE.md`.
- After completing a milestone, update `docs/PROJECT_STATE.md` (keep it strictly under 100 lines, capturing current verified state only).

## Guardrails & Quality Gates
- **IPM Knowledge Base**: `app/knowledge/ipm_cards.yaml` must cover all 38 canonical classes using active-ingredient names only (never fabricate chemical dosages or brand rates).
- **Severity Proxy**: `app/severity.py` is an HSV/ExG + optional Grad-CAM heuristic proxy, not pixel-segmented ground truth — always keep that framing in responses and docs.
- **Pre-commit Verification**: Keep `.\.venv\Scripts\python.exe -m ruff check .` and full `pytest` green before commits.
- **Test Integrity**: Never weaken or delete existing test assertions to make a failing test pass; always fix the root cause.

## Environment & Verification (Windows PowerShell)
- Always run Python unbuffered via the workspace virtualenv: `.\.venv\Scripts\python.exe -u`.
- Run API/FastAPI tests outside the terminal sandbox (due to Starlette `TestClient` loopback socketpair behavior on Windows):
  `.\.venv\Scripts\python.exe -u -m pytest tests/app/ -v`
- Run ML, calibration, and regression tests inside the sandbox:
  `.\.venv\Scripts\python.exe -u -m pytest --ignore=tests/app -v`
- Run full suite + lint:
  `.\.venv\Scripts\python.exe -m ruff check .`
  `.\.venv\Scripts\python.exe -u -m pytest tests/ -v`

## Protected Paths & Git Hygiene
- Never modify or delete `runs/`, `results/stage2/error_analysis/`, or locked evaluation splits (`field_test`, `pv_clean_test`).
- Never stage or commit `runs/`, `data/`, `.venv/`, `app.db`, `*.db`, `*.sqlite3`, `*.pth`, `*.npy`, or untracked figure PNGs.
- Do NOT commit or push changes unless explicitly requested by the user.

## Execution Discipline
- For multi-file changes, present a concise plan and ask before proceeding if requirements are ambiguous; keep diffs minimal and scoped strictly to requested files.
- Avoid scanning `ml/legacy/`, `ml/visualizations/`, or `results/` unless explicitly requested.
- Keep frontend DOM updates XSS-safe (`textContent` / `createElement`, never unescaped `innerHTML`) and localize all user-facing UI strings across `en`, `te`, and `hi` in `app/static/strings.json`.
