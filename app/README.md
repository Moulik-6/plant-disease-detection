# AgriScan: Plant Disease Screening & Diagnosis Web Application

Mobile-first FastAPI backend (`app/`) for **102-class (27-crop)** plant disease screening, differential diagnosis, heuristic severity estimation, and grounded IPM field advisories (`en`/`te`/`hi`), paired with the React/TypeScript/Vite/Tailwind frontend in `frontend/` (running on `http://localhost:8080`). `app/static/` remains mounted at `/` on `http://127.0.0.1:8000/` as the legacy/fallback vanilla JS UI.

---

## ⚠️ Important Dataset Licensing & Non-Commercial Notice

> [!CAUTION]
> **Licensing Restrictions on Model Weights & Imagery**:
> This repository distributes code, configs, and manifest CSV metadata only (no raw imagery or trained weights). **PlantVillage** is **CC0 1.0**, **PlantDoc** is **CC BY 4.0**, and **PlantWild v1/v2** is **CC BY-NC-ND 4.0**.
> Models and checkpoints trained with PlantWild data (including Stage-II/III and v3 ONNX ensembles) inherit non-commercial restrictions.
> **You MUST NOT distribute, monetize, deploy commercially, or publish modified derivatives of these trained weights without explicit permission from the original dataset authors.**

---

## Architecture Overview

```
  React Frontend (frontend/, http://localhost:8080)
  or Legacy Static UI (app/static/, http://127.0.0.1:8000)
                        |
            HTTP / REST API (FastAPI)
                        |
        [Stage 1: Quality Gate] -> [Stage 2: Plant Gate (HSV/ExG + Flat-UI Guard)]
                        |
        +---------------+---------------+
        |                               |
   [POST /predict]               [POST /gradcam]
   (optional crop filter,        (PyTorch / checkpoint
    27 crops)                     modes; 503/null in ONNX-only)
        |                               |
  Per-Model Crop/Resize          EXIF-Transpose & Preprocess
  (384 / 392 / 224 + norm)              |
        |                       PyTorch Grad-CAM Overlay
  Calibrated Ensemble               (501 on Fusion)
  (v3 3-family ONNX or PyTorch,
   geometric fusion + neg_entropy OOD,
   crop-sum ambiguity guardrail)
        |
  [Stage 3: Severity Proxy] -> [Stage 4: IPM Advisory]
        |
  Optional Open-Meteo Weather + SQLite History / Feedback
```

---

## Configuration & Environment Variables

All settings can be configured via environment variables (see `.env.example`) or `app/config.yaml` (v3 102-class ONNX CPU defaults; Stage-III v2 PyTorch config is preserved in `app/config.v2.yaml`; calibration JSON `"weights"` are auto-loaded when neither `APP_WEIGHTS` nor explicit `weights` are passed):

| Environment Variable | Default (`app/config.yaml`) | Description |
|---|---|---|
| `APP_MODE` | `ensemble` | `ensemble` (v3 3-family ONNX) or `light` (single `b_v2_efficientnet_v2_s`). |
| `APP_BACKEND` | `onnx` | Inference runtime: `onnx` (`CPUExecutionProvider`, default) or `pytorch`. |
| `APP_ORT_ALLOW_SPINNING` | `0` (`false`) | ORT `session.intra_op.allow_spinning` (`0` disables spin-wait contention). |
| `APP_ORT_INTRA_OP_THREADS` | `4` | ONNX Runtime CPU intra-op thread count. |
| `APP_ORT_INTER_OP_THREADS` | `1` | ONNX Runtime CPU inter-op thread count. |
| `APP_ONNX_DIR` | `runs/onnx_3fam_v3` | Directory containing v3 ONNX models and `class_map.json`. |
| `APP_ONNX_MODELS` | `effnetv2_s_fp32.onnx, dinov2_vitb14_int8.onnx, bioclip2_vitl14_int8.onnx` | Comma-separated `.onnx` paths in `runs/onnx_3fam_v3/`. |
| `APP_WEIGHTS` | `[0.333333, 0.333333, 0.333334]` | Comma-separated positive ensemble weights (auto-loaded from calibration JSON if unset). |
| `APP_ENSEMBLE_FUSION` | `geometric` | Probability fusion mode: `geometric` (v3 default) or `arithmetic` (v2). |
| `APP_PREPROCESS_MODE` | `crop` | Resize mode: `crop` (v3 shorter-edge resize + center crop), `squash`, or `auto`. |
| `APP_OOD_METHOD` | `neg_entropy` | OOD gate: `neg_entropy` (v3 default), `energy`, or `vim_react`. |
| `APP_OOD_NEG_ENTROPY_THRESHOLD` | `-2.179649` (`id_cov_90`) | Lower bound on `linear_mean_negative_entropy` (`scores < thr` trigger `not_recognised`). |
| `APP_CALIBRATION` | `results/v3_ensemble_eval.json` | Path to calibration JSON (`T = 1.0`, `confident >= 0.60`, `uncertain >= 0.30`, `neg_entropy` operating points). |
| `APP_CHECKPOINTS` | `[]` | Optional comma-separated `.pth` checkpoints for `APP_BACKEND=pytorch` or Grad-CAM. |
| `APP_TTA` | `false` | Enable 2x horizontal-flip Test-Time Augmentation in logit space. |
| `APP_GRADCAM` | `false` | Load primary PyTorch backbone for Grad-CAM (returns `gradcam_image=null` cleanly in ONNX-only mode). |
| `APP_UNIFIED_CLASSES` | `ml/configs/labels/unified_classes_v3.yaml` | Fallback class taxonomy YAML (102 classes / 27 crops). |
| `APP_DB` | `app.db` | Path to the SQLite history database. |
| `APP_DEVICE` | `cpu` | Execution device: `auto`, `cpu`, or `cuda`. |
| `APP_STORE_IMAGES` | `0` | Whether to store uploaded raw image files to disk (`0` = disabled, `1` = `app/uploads`). |
| `APP_CORS_ORIGINS` | `[]` (disabled) | Comma-separated allowed CORS origins (set `"http://localhost:8080,http://127.0.0.1:8080"` for `frontend/`). |

---

## Running Locally (Windows PowerShell)

### 1. Setup Environment
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-app.txt
```

### 2. Start Backend & React Frontend (Two Terminals)

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`, v3 ONNX 102-Class Ensemble)**
```powershell
.\.venv\Scripts\Activate.ps1
$env:APP_CORS_ORIGINS="http://localhost:8080,http://127.0.0.1:8080"
$env:APP_BACKEND="onnx"
$env:APP_ONNX_DIR="runs/onnx_3fam_v3"
$env:APP_CALIBRATION="results/v3_ensemble_eval.json"
.\.venv\Scripts\python.exe -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Frontend (`http://localhost:8080`)**
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:8080` for the primary React UI, or `http://127.0.0.1:8000/` for the legacy/fallback static UI in `app/static/`.

---

## Running with Docker

### 1. Build the Docker Image
The image contains only Python code and dependencies; no model checkpoints are baked into the container.
```bash
docker build -t agriscan-app:latest .
```

### 2. Run the Container
The image includes `results/v3_*.json`, `results/stage3/*.json`, and `results/stage2/calibration/*.json` and defaults to `APP_BACKEND=onnx` with `APP_ONNX_DIR=/workspace/runs/onnx_3fam_v3`. Mount your `runs/` bundle and writable `data/` folder:
```bash
docker run -d \
  --name agriscan \
  -p 8000:8000 \
  -v $(pwd)/runs:/workspace/runs:ro \
  -v $(pwd)/data:/workspace/data:rw \
  -e APP_ORT_ALLOW_SPINNING="0" \
  -e APP_DEVICE="cpu" \
  agriscan-app:latest
```

---

## API Endpoints Summary

### `GET /health`
Returns system status, mode, `backend`, `device`, loaded models, active ensemble `weights`, and calibration thresholds:
```bash
curl http://localhost:8000/health
```

### `GET /classes`
Returns the taxonomy of all **102 unified classes** across **27 crops** with crop name, condition, and binary health indicator:
```bash
curl http://localhost:8000/classes
```

### `POST /predict`
Classifies a crop leaf image with optional Grad-CAM heatmap (`gradcam_available=false` and `gradcam_image=null` when running ONNX-only without `.pth` checkpoints) and optional `crop` filter (`auto` or any of the 27 canonical crops); in `auto` mode, returns `needs_crop_confirmation` and `candidate_crops` when cross-crop ambiguity is detected (`crop_filter` is echoed when filtered):
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "image=@sample_leaf.jpg" \
  -F "gradcam=true" \
  -F "crop=Corn (maize)"
```

### `POST /gradcam`
Returns raw PNG image bytes containing the Grad-CAM attention overlay:
```bash
curl -X POST "http://localhost:8000/gradcam" \
  -F "image=@sample_leaf.jpg" \
  --output heatmap.png
```
*Note: Returns `501 Not Implemented` if the loaded ensemble contains dual-backbone fusion models.*

### `GET /history`
Retrieves past diagnostic records from the SQLite database:
```bash
curl "http://localhost:8000/history?limit=20"
```

### `DELETE /history`
Clears all saved prediction records:
```bash
curl -X DELETE "http://localhost:8000/history"
```

---

## Multi-Language Support
- Primary React frontend strings (`en`, `te`, `hi`) are maintained in [`frontend/src/lib/i18n.ts`](../frontend/src/lib/i18n.ts).
- Legacy/fallback static UI strings are externalized in [`app/static/strings.json`](strings.json) across English (`en`), Telugu (`te`), and Hindi (`hi`).
