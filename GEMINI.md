# Workspace Instructions (AgriScan / Plant Disease Detection)

## Project Overview
- **Project**: AgriScan — **102-class (27-crop)** plant disease screening and differential diagnosis system (`93,310`-image `manifest_v3.csv`, `ml/configs/labels/unified_classes_v3.yaml`), built atop the Stage-II/III 38-class benchmark (`75,425`-image `manifest_v2`, `72,186` pHash clusters).
- **Branch State**: `main` with Track A + Track B Stages B1–B4 integrated; historical IEEEtran `v27` paper assets & `app/config.v2.yaml` preserved (`v27` LaTeX drafts backed up externally).
- **Models & Serving Defaults**: `app/config.yaml` defaults to the **v3 3-family ONNX CPU bundle** (`runs/onnx_3fam_v3/`, `479.58 MB`: `effnetv2_s_fp32.onnx` `384px` + `dinov2_vitb14_int8.onnx` `392px` + `bioclip2_vitl14_int8.onnx` `224px` + `class_map.json`; equal weights `[0.333333, 0.333333, 0.333334]`, `ensemble_fusion: "geometric"`, `preprocess_mode: "crop"`, `ood_method: "neg_entropy"`, `ood_neg_entropy_threshold: -2.179649` from `results/v3_ensemble_eval.json` -> `87.06%` PT / `86.46%` ORT `field_test` Top-1, `0.8671` OOD AUROC). Stage-III v2 PyTorch (`app/config.v2.yaml`, `results/stage3/b_v2_ensemble.json`) and `light` mode (`b_v2_efficientnet_v2_s` + `results/stage3/b_v2_effnet.json`) remain supported; `app/predictor.py` lazy-imports `torch` and exposes `weights`, `backend`, `ood_method`, and `ood_threshold` on `/health`.
- **Stack**: FastAPI + Pydantic v2 (`app/`), SQLite (`app/db.py`), React 19 + TypeScript + TanStack Start + Vite + Tailwind (`frontend/` on `http://localhost:8080`, `en`/`te`/`hi` in `frontend/src/lib/i18n.ts`), plus fallback vanilla JS UI (`app/static/`, `app/static/strings.json`).
- **5-Stage `app/` Pipeline**: `quality_gate` (`app/quality_gate.py`) -> `plant_gate` (`app/plant_gate.py`, HSV/ExG/texture + flat-foliage UI guard) -> `predictor` (`app/predictor.py`, optional `crop` filter across `auto` + 27 crops, crop-sum ambiguity guardrail, `needs_crop_confirmation`, `candidate_crops`) + optional Grad-CAM -> `severity` (`app/severity.py`) -> `advisory` (`app/advisory.py`) + optional `weather` (`app/weather.py`) + `plot_id` history / `POST /feedback`.
- **Canonical Results & Scripts**:
  - **Results JSONs (`results/`)**: `results/manifest_v3_audit.json`, `results/v3_ensemble_eval.json`, `results/v3_onnx_parity.json`, `results/t2_stage_a_eval/`, `results/stage3/{b_v2_ensemble,b_v2_ensemble_tta,b_v2_effnet,b_v2_light,b_v2_ablation_no_phone,b_v2_ablation_no_ema_cutmix,ood_ablation_report,production_audit}.json`, `results/revision_r3..r6_*.json`, `results/verify_paper_v27_report.json` (`10/10` PASS).
  - **Scripts (`scripts/`)**: `build_manifest_v3.py`, `eval_v3_ensemble.py`, `export_3fam_onnx.py`, `ec2_train_v3.sh`, `export_onnx.py`, `quantize_vit_onnx.py`, `benchmark_onnx_vs_pytorch.py`, `audit_production.py`, `evaluate_ood_ablation.py`, `build_paper_pack.py`, `generate_v27_figures.py`, `plot_ood_and_crop_ablations.py`, `stitch_gradcam.py`, `morning_paper_pack.ps1`, and `scripts/paper_audits/{run_r3_audit,run_r4_audit,run_r5_micro_audit,run_r6_micro_audit,verify_paper_v27}.py`.
  - **Deployment / S3**: `Dockerfile` (`APP_BACKEND=onnx`, `APP_ONNX_DIR=/workspace/runs/onnx_3fam_v3`, copies `results/v3_*.json` + `results/stage3/*.json`, `APP_ORT_ALLOW_SPINNING=0`), `.dockerignore`, `.env.example`, `download_weights.ps1` (v2 legacy release), `start_agriscan.ps1`, `.github/workflows/{ci.yml,ci_docker_paper.yml}`, S3 bucket `s3://plantdoc-checkpoints-results-2026`.

## Session Memory Rule
- Before starting any non-trivial task, read `docs/PROJECT_STATE.md`.
- After completing a milestone, update `docs/PROJECT_STATE.md` (keep it strictly under 100 lines, capturing current verified state only).

## Guardrails & Quality Gates
- **IPM Knowledge Base**: `app/knowledge/ipm_cards{,.te,.hi}.yaml` must cover all 102 canonical classes (`unified_classes_v3.yaml` / `runs/onnx_3fam_v3/class_map.json`) with 1:1 key parity using active-ingredient names only (never fabricate chemical dosages or brand rates).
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
