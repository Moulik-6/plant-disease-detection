# AgriScan: Plant Disease Screening & Diagnosis Web Application

Mobile-first FastAPI backend (`app/`) for 38-class plant disease screening, differential diagnosis, Grad-CAM explainability, heuristic severity estimation, and grounded IPM field advisories, paired with the React/TypeScript/Vite/Tailwind frontend in `frontend/` (running on `http://localhost:8080`). `app/static/` remains mounted at `/` on `http://127.0.0.1:8000/` as the legacy/fallback vanilla JS UI.

---

## ⚠️ Important Dataset Licensing & Non-Commercial Notice

> [!CAUTION]
> **Licensing Restrictions on Model Weights**:
> Images from the **PlantWild** dataset are distributed under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** licence.
> Models and checkpoints trained with PlantWild data (including all mixed-training Stage-II models and ensembles) inherit these non-commercial restrictions.
> **You MUST NOT distribute, monetize, deploy commercially, or publish modified derivatives of these trained weights without explicit permission from the original dataset authors.**

---

## Architecture Overview

```
  React Frontend (frontend/, http://localhost:8080)
  or Legacy Static UI (app/static/, http://127.0.0.1:8000)
                        |
            HTTP / REST API (FastAPI)
                        |
        [Stage 1: Quality Gate] -> [Stage 2: Plant Gate]
                        |
        +---------------+---------------+
        |                               |
   [POST /predict]               [POST /gradcam]
        |                               |
  EXIF-Transpose & Squash     EXIF-Transpose & Squash
      (224 x 224)                   (224 x 224)
        |                               |
  Calibrated Ensemble         PyTorch Grad-CAM Overlay
  (Optional weights + TTA)        (501 on Fusion)
        |
  [Stage 3: Severity Proxy] -> [Stage 4: IPM Advisory]
        |
  Optional Open-Meteo Weather + SQLite History / Feedback
```

---

## Configuration & Environment Variables

All settings can be configured via environment variables or `app/config.yaml` (which currently defaults to Stage-II v1 `b_mixed_*` until `v2.0-freeze`; override with the Stage-III `b_v2` paths below):

| Environment Variable | Default (`app/config.yaml`) | Description |
|---|---|---|
| `APP_MODE` | `ensemble` | `ensemble` (3-model) or `light` (single model). |
| `APP_CHECKPOINTS` | `b_mixed_*` (`resnet50`, `efficientnet_v2_s`, `vit_b_16`) | Comma-separated paths to `.pth` model checkpoints to ensemble. |
| `APP_WEIGHTS` | `null` (uniform `1/N`) | Optional comma-separated positive ensemble weights (e.g. Stage-III simplex weights). |
| `APP_TTA` | `false` | Enable 2x horizontal-flip Test-Time Augmentation in logit space. |
| `APP_CALIBRATION` | `results/stage2/calibration/b_ensemble.json` | Path to calibration JSON (`results/stage3/b_v2_ensemble.json` for Stage-III `b_v2`). |
| `APP_DB` | `app.db` | Path to the SQLite history database. |
| `APP_DEVICE` | `auto` | Execution device: `auto`, `cpu`, or `cuda`. |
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

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`, Stage-III `b_v2` Ensemble)**
```powershell
.\.venv\Scripts\Activate.ps1
$env:APP_CORS_ORIGINS="http://localhost:8080,http://127.0.0.1:8080"
$env:APP_CHECKPOINTS="runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth"
$env:APP_WEIGHTS="0.23103831256354718,0.3035288108202008,0.46543287661625204"
$env:APP_CALIBRATION="results/stage3/b_v2_ensemble.json"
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
Mount your local checkpoints and data folder as volumes:
```bash
docker run -d \
  --name agriscan \
  -p 8000:8000 \
  -v $(pwd)/runs:/workspace/runs:ro \
  -v $(pwd)/results:/workspace/results:ro \
  -v $(pwd)/data:/workspace/data:rw \
  -e APP_CHECKPOINTS="/workspace/runs/resnet50/best.pth,/workspace/runs/vit/best.pth" \
  -e APP_CALIBRATION="/workspace/results/calibration.json" \
  -e APP_DEVICE="cpu" \
  agriscan-app:latest
```

---

## API Endpoints Summary

### `GET /health`
Returns system status, device, loaded models, and calibration parameters:
```bash
curl http://localhost:8000/health
```

### `GET /classes`
Returns the taxonomy of all 38 unified classes with crop name, condition, and binary health indicator:
```bash
curl http://localhost:8000/classes
```

### `POST /predict`
Classifies a crop leaf image with optional Grad-CAM heatmap:
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "image=@sample_leaf.jpg" \
  -F "gradcam=true"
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
