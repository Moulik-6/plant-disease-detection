# Workspace Instructions (AgriScan / Plant Disease Detection)

## Project Overview
- **Project**: AgriScan — 38-class PlantVillage / PlantDoc / PlantWild plant disease screening and differential diagnosis system.
- **Models**: Regime-B 3-model ensemble (`resnet50` + `efficientnet_v2_s` + `vit_b_16`, calibrated with temperature scaling) plus `APP_MODE=light` (`efficientnet_v2_s`).
- **Stack**: FastAPI + Pydantic v2 (`app/`), SQLite diagnosis history (`app/db.py`), HSV+ExG Non-Plant Gatekeeper (`app/plant_gate.py`), and vanilla JS/HTML/CSS frontend (`app/static/`).

## Session Memory Rule
- Before starting any non-trivial task, read `docs/PROJECT_STATE.md`.
- After completing a milestone, update `docs/PROJECT_STATE.md` (keep it strictly under 100 lines, capturing current verified state only).

## Environment & Verification (Windows PowerShell)
- Always run Python unbuffered via the workspace virtualenv: `.\.venv\Scripts\python.exe -u`.
- Run API/FastAPI tests outside the terminal sandbox (due to Starlette `TestClient` loopback socketpair behavior on Windows):
  `.\.venv\Scripts\python.exe -u -m pytest tests/app/ -v`
- Run ML, calibration, and regression tests inside the sandbox:
  `.\.venv\Scripts\python.exe -u -m pytest --ignore=tests/app -v`
- Never weaken or delete existing test assertions to make a failing test pass; always fix the root cause.

## Protected Paths & Git Hygiene
- Never modify or delete `runs/`, `results/stage2/error_analysis/`, or locked evaluation splits (`field_test`, `pv_clean_test`).
- Never stage or commit `*.db`, `*.sqlite3`, `*.pth`, `*.npy`, or untracked figure PNGs.
- Do NOT commit or push changes unless explicitly requested by the user.

## Execution Discipline
- For multi-file changes, present a concise plan and ask before proceeding if requirements are ambiguous; keep diffs minimal and scoped strictly to requested files.
- Avoid scanning `ml/legacy/`, `ml/visualizations/`, or `results/` unless explicitly requested.
- Keep frontend DOM updates XSS-safe (`textContent` / `createElement`, never unescaped `innerHTML`) and localize all user-facing UI strings across `en`, `te`, and `hi` in `app/static/strings.json`.
