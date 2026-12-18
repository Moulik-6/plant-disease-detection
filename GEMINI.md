# Workspace Instructions (AgriScan / Plant Disease Detection)

## Project Overview
- **Project**: AgriScan — 38-class PlantVillage / PlantDoc / PlantWild plant disease screening and differential diagnosis system (`75,425`-image `manifest_v2`, `72,186` pHash clusters).
- **Branch State**: Clean `main` (post-`c6717c0`); local LaTeX `paper_v*` drafts, `paper_upload/`, and legacy audit scripts removed (`v27` IEEEtran submission backed up externally).
- **Models & Serving Defaults**: Stage-III Regime-B v2 3-model Simplex ensemble (`resnet50` + `efficientnet_v2_s` + `vit_b_16`, `w3 = [0.2310, 0.3035, 0.4654]`, `results/stage3/b_v2_ensemble.json`, $T = 0.8220$, `confident >= 0.7858`, `uncertain >= 0.4325`; `77.19%` `field_test` Top-1, `0.7693` Macro-F1, `0.0259` ECE, `99.03%` `pv_clean_test`, `99.42%` full `pv_test`). Light mode in `app/config.yaml` defaults to `b_v2_efficientnet_v2_s` + `results/stage3/b_v2_effnet.json` ($T = 0.9095$, `0.8363` / `0.4677`); `b_v2_light` (`efficientnet_b0`, `72.05%` `field_test`) is benchmarked in `results/stage3/b_v2_light.json`. `app/predictor.py` auto-loads calibration `"weights"`, supports `APP_BACKEND=pytorch|onnx` (`APP_ORT_ALLOW_SPINNING=0` -> ORT `session.intra_op.allow_spinning=0`), and `/health` exposes `weights` and `backend`.
- **Stack**: FastAPI + Pydantic v2 (`app/`), SQLite (`app/db.py`), React 19 + TypeScript + TanStack Start + Vite + Tailwind (`frontend/` on `http://localhost:8080`, `en`/`te`/`hi` in `frontend/src/lib/i18n.ts`), plus fallback vanilla JS UI (`app/static/`, `app/static/strings.json`).
- **5-Stage `app/` Pipeline**: `quality_gate` (`app/quality_gate.py`) -> `plant_gate` (`app/plant_gate.py`, HSV/ExG/texture + flat-foliage UI guard) -> `predictor` (`app/predictor.py`, optional `crop` filter across `auto` + 14 crops, crop-sum ambiguity guardrail, `needs_crop_confirmation`, `candidate_crops`) + Grad-CAM -> `severity` (`app/severity.py`) -> `advisory` (`app/advisory.py`) + optional `weather` (`app/weather.py`) + `plot_id` history / `POST /feedback`.
- **Canonical Results & Scripts**:
  - **Results JSONs (`results/`)**: `results/stage3/{b_v2_ensemble,b_v2_ensemble_tta,b_v2_effnet,b_v2_light,b_v2_ablation_no_phone,b_v2_ablation_no_ema_cutmix,ood_ablation_report,production_audit}.json`, `results/revision_r3_audit.json`, `results/revision_r4_audit.json`, `results/revision_r5_micro.json`, `results/revision_r6_micro.json`, `results/verify_paper_v27_report.json` (`10/10` PASS).
  - **Scripts (`scripts/`)**: `export_onnx.py`, `quantize_vit_onnx.py`, `benchmark_onnx_vs_pytorch.py`, `audit_production.py`, `evaluate_ood_ablation.py`, `build_paper_pack.py`, `generate_v27_figures.py`, `plot_ood_and_crop_ablations.py`, `stitch_gradcam.py`, `morning_paper_pack.ps1`, and `scripts/paper_audits/{run_r3_audit,run_r4_audit,run_r5_micro_audit,run_r6_micro_audit,verify_paper_v27}.py`.
  - **Deployment / S3**: `Dockerfile` (copies `results/stage3/*.json`, `APP_ORT_ALLOW_SPINNING=0`), `.dockerignore`, `.env.example`, `download_weights.ps1`, `start_agriscan.ps1`, `.github/workflows/{ci.yml,ci_docker_paper.yml}`, S3 bucket `s3://plantdoc-checkpoints-results-2026`.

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
  `.\.venv\Scripts\python.exe -u -m pytest -ra`
- Run frontend checks (`frontend/`):
  `cd frontend; npx tsc --noEmit; npm.cmd test; npm.cmd run build`

## Protected Paths & Git Hygiene
- Never modify or delete `runs/`, canonical `results/*.json`, `results/stage2/error_analysis/`, `data/manifest_v2.csv`, or locked evaluation splits (`field_test`, `pv_clean_test`).
- Never stage or commit `.agents/`, `runs/`, `data/`, `.venv/`, `.env`, `app.db`, `*.db`, `*.sqlite*`, `*.pth`, `*.onnx`, `*.npy`, `*.zip`, or untracked figure PNGs.
- Do NOT commit or push changes unless explicitly requested by the user.

## Execution Discipline
- For multi-file changes, present a concise plan and ask before proceeding if requirements are ambiguous; keep diffs minimal and scoped strictly to requested files.
- Avoid scanning `ml/legacy/`, `ml/visualizations/`, or large `results/` JSONs unless explicitly requested.
- Keep frontend DOM updates XSS-safe (`textContent` / `createElement` in `app/static/`, React JSX escaping in `frontend/`) and localize all user-facing UI strings across `en`, `te`, and `hi` in `frontend/src/lib/i18n.ts` and `app/static/strings.json`.
