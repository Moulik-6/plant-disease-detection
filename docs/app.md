# Plant Disease Detection Web Application Documentation

This document describes the design, deployment, calibrated decision thresholds, operation, and verification of the AgriScan plant disease detection web service (`app/`) and its React/TypeScript frontend (`frontend/`).

---

## 1. Safety, Ethics & Dataset Licensing Notice

### Calibration, Operating Points & Measured Field Accuracy
Field accuracy (`77.19%` top-1 for the Stage-III 3-model `b_v2` ensemble; `76.94%` with 2x TTA; `75.54%` for `b_v2` EfficientNetV2-S; `72.05%` for `b_v2_light` EfficientNet-B0) is lower than controlled laboratory benchmark accuracy (`98.51–99.11%`). To communicate uncertainty and filter out-of-taxonomy plant imagery, `PlantDiseasePredictor` averages member softmax probabilities (with optional simplex weights and 2x horizontal-flip TTA), converts the ensemble distribution to log-probabilities, applies post-hoc temperature scaling ($T$) fitted on `field_val` via [ml/analysis/calibrate.py](../ml/analysis/calibrate.py), and maps the top calibrated probability $p_{\max}$ against two operating-point thresholds fitted strictly on `field_val` / `unknown_val` and measured on held-out `field_test` ($N = 1,574$) and `unknown_test` ($N = 5,501$):

#### Stage-III Default Ensemble (`b_v2_ensemble.json`, 3-Model `b_v2` Ensemble, $T = 0.8220$, `AUROC = 0.7469`)
Source: [results/stage3/b_v2_ensemble.json](../results/stage3/b_v2_ensemble.json) (`ECE`: `0.0793` &rarr; `0.0259`; simplex weights `[0.2310, 0.3035, 0.4654]`; overall `field_test` accuracy `77.19%` = `1,215 / 1,574`)

| Status | Calibrated Probability Range | Basis / Operating Point | `field_test` Coverage / Accepted Accuracy | Unknown Rejected (`unknown_test`) | Accepted Samples |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`confident`** | $p_{\max} \ge 0.7858$ | Maximum Youden's $J$ (`youden_j`, `0.785789`) | **59.34%** / **92.08%** | **75.95%** *(at 0.7858)* | 934 / 1,574 |
| **`uncertain`** | $0.4325 \le p_{\max} < 0.7858$ | Between `keep_90_known` (`0.432547`) and `youden_j` | **90.98%** *(cumulative $\ge 0.4325$)* / **81.15%** | **31.72%** *(at 0.4325)* | 1,432 / 1,574 |
| **`not_recognised`** | $p_{\max} < 0.4325$ | Below `keep_90_known` threshold (`0.432547`) | — *(abstained)* | — | — |

*(Note: A third high-precision operating point `acc_90_max_cov` at threshold `0.7817` is recorded in `b_v2_ensemble.json`: `59.72%` coverage (`940 / 1,574`), `92.02%` accepted accuracy, and `75.60%` unknown rejection. With 2x TTA in [b_v2_ensemble_tta.json](../results/stage3/b_v2_ensemble_tta.json), $T = 0.8201$, `ECE`: `0.0788` &rarr; `0.0230`, `youden_j` `0.7677` achieves `62.13%` coverage / `91.82%` accepted accuracy / `73.57%` unknown rejection.)*

#### Stage-III Light Mode (`b_v2_light.json`, `b_v2_light_efficientnet_b0`, $T = 0.8934$, `AUROC = 0.7040`)
Source: [results/stage3/b_v2_light.json](../results/stage3/b_v2_light.json) (`ECE`: `0.0435` &rarr; `0.0305`; overall `field_test` accuracy `72.05%`)

| Status | Calibrated Probability Range | Basis / Operating Point | `field_test` Coverage / Accepted Accuracy | Unknown Rejected (`unknown_test`) | Accepted Samples |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`confident`** | $p_{\max} \ge 0.7095$ | Maximum Youden's $J$ (`youden_j`, `0.709542`) | **61.69%** / **87.74%** | **68.59%** *(at 0.7095)* | 971 / 1,574 |
| **`uncertain`** | $0.3770 \le p_{\max} < 0.7095$ | Between `keep_90_known` (`0.376971`) and `youden_j` | **90.85%** *(cumulative $\ge 0.3770$)* / **76.29%** | **27.41%** *(at 0.3770)* | 1,430 / 1,574 |
| **`not_recognised`** | $p_{\max} < 0.3770$ | Below `keep_90_known` threshold (`0.376971`) | — *(abstained)* | — | — |

*(Note: Until `v2.0-freeze`, `app/config.yaml` defaults remain pinned to Stage-II v1: `b_mixed_*` + [results/stage2/calibration/b_ensemble.json](../results/stage2/calibration/b_ensemble.json) with $T = 0.9078$, `confident >= 0.6782`, `uncertain >= 0.4290`, and `b_effnet.json` with $T = 1.0675$, `confident >= 0.8042`, `uncertain >= 0.5024`. Pass `APP_CHECKPOINTS`, `APP_WEIGHTS`, and `APP_CALIBRATION` as shown below to serve Stage-III `b_v2`.)*

- **Agricultural Decision Warning**: Never apply restricted or expensive fungicides/pesticides based solely on automated screening. Always inspect physical symptoms and consult certified agricultural extension officers before treatment.

### PlantWild Non-Commercial Licensing Clause
The **PlantWild** dataset is released under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** licence.
- All model checkpoints fine-tuned or trained on PlantWild (including Stage-II mixed runs) inherit these non-commercial restrictions.
- You **MUST NOT** use or deploy these model checkpoints in commercial applications or SaaS products, nor publish derived weights, without prior written permission from the original dataset copyright holders.

---

## 2. Configuration & Environment Variables

| Environment Variable | Default (`ensemble` mode) | `APP_MODE=light` Default | Description |
| :--- | :--- | :--- | :--- |
| `APP_MODE` | `"ensemble"` | `"light"` | Selects 3-model ensemble vs. single-model light mode |
| `APP_CHECKPOINTS` | `b_mixed_*` in `config.yaml` *(override to `b_v2_*`)* | `runs/b_mixed_efficientnet_v2_s/.../best.pth` | Comma-separated `.pth` checkpoint paths |
| `APP_WEIGHTS` | `null` *(uniform `1/N`)* | `null` | Optional comma-separated positive ensemble weights |
| `APP_TTA` | `false` | `false` | Enable 2x horizontal-flip TTA in logit space |
| `APP_CALIBRATION` | `results/stage2/calibration/b_ensemble.json` *(override to `results/stage3/b_v2_ensemble.json`)* | `results/stage2/calibration/b_effnet.json` | Calibration JSON loading `temperature` and `operating_points` |
| `APP_CORS_ORIGINS` | `[]` *(disabled)* | `[]` | Comma-separated CORS origins (e.g. `http://localhost:8080,http://127.0.0.1:8080`) |
| `APP_TEMPERATURE` | `0.9078` *(from JSON)* | `1.0675` *(from JSON)* | Explicit temperature scalar override |
| `APP_CONFIDENT_THRESHOLD` | `0.6782` *(Youden $J$)* | `0.8042` *(Youden $J$)* | Cutoff at or above which status is `"confident"` (`APP_THRESHOLD` alias) |
| `APP_UNCERTAIN_THRESHOLD` | `0.4290` *(keep 90% known)* | `0.5024` *(keep 90% known)* | Lower cutoff for `"uncertain"`; below this yields `"not_recognised"` |
| `APP_DB` | `"app.db"` | `"app.db"` | SQLite diagnosis history path |
| `APP_DEVICE` | `"auto"` | `"auto"` | `"auto"`, `"cpu"`, or `"cuda"` |
| `APP_STORE_IMAGES` | `"0"` | `"0"` | Store uploaded images on disk (`1` = enable, `0` = disable) |

---

## 3. API Endpoints Reference

### `GET /health`
- **Purpose**: Readiness and liveness check exposing active mode, loaded checkpoints, fitted temperature, and active status thresholds.
- **Response**:
```json
{
  "status": "ok",
  "mode": "ensemble",
  "device": "cpu",
  "models_loaded": 3,
  "model_names": ["resnet50", "efficientnet_v2_s", "vit_b_16"],
  "loaded_models": [
    {
      "architecture": "resnet50",
      "path": "runs/b_mixed_resnet50/20261121_131527/best.pth"
    },
    {
      "architecture": "efficientnet_v2_s",
      "path": "runs/b_mixed_efficientnet_v2_s/20261121_122244/best.pth"
    },
    {
      "architecture": "vit_b_16",
      "path": "runs/b_mixed_vit_b_16/20261121_134843/best.pth"
    }
  ],
  "calibration": {
    "temperature": 0.9077910747054088,
    "threshold": 0.6781963109970093,
    "confident_threshold": 0.6781963109970093,
    "uncertain_threshold": 0.4289683401584625,
    "thresholds": {
      "confident": 0.6781963109970093,
      "uncertain": 0.4289683401584625
    },
    "operating_points": {
      "youden_j": { "threshold": 0.6781963109970093 },
      "keep_90_known": { "threshold": 0.4289683401584625 },
      "acc_90_max_cov": { "threshold": 0.8248436450958252 }
    },
    "source": "results/stage2/calibration/b_ensemble.json"
  },
  "temperature": 0.9077910747054088,
  "threshold": 0.6781963109970093,
  "confident_threshold": 0.6781963109970093,
  "uncertain_threshold": 0.4289683401584625,
  "thresholds": {
    "confident": 0.6781963109970093,
    "uncertain": 0.4289683401584625
  }
}
```

### `GET /classes`
- **Purpose**: Returns the full catalog of 38 disease categories recognized by the unified model.
- **Response**:
```json
[
  {
    "class_name": "Tomato___Late_blight",
    "crop": "Tomato",
    "condition": "Late blight",
    "healthy": false
  },
  {
    "class_name": "Apple___healthy",
    "crop": "Apple",
    "condition": "Healthy",
    "healthy": true
  }
]
```

### `POST /predict`
- **Parameters**:
  - `image` (Multipart File): Leaf photograph (`image/jpeg`, `image/png`, `image/webp`). Max size: 5 MB.
  - `gradcam` (Form Bool): Whether to compute and return Grad-CAM attention heatmap overlay.
  - `plot_id` (Optional Form String): Optional plot identifier persisted to SQLite history.
  - `lat`, `lon` (Optional Form Float): Optional coordinates for Open-Meteo spray-window & humidity risk (`weather`).
- **Response** (`PredictionResponse`, including heuristic `severity` proxy and grounded `advisory` IPM card):
```json
{
  "request_id": "f81d4fae-7dec-11d0-a765-00a0c91e6bf6",
  "is_plant": true,
  "predicted_class": "Tomato___Late_blight",
  "crop": "Tomato",
  "condition": "Late blight",
  "healthy": false,
  "confidence": 0.968,
  "status": "confident",
  "top3": [
    {
      "class_name": "Tomato___Late_blight",
      "crop": "Tomato",
      "condition": "Late blight",
      "healthy": false,
      "confidence": 0.968,
      "probability": 0.968
    },
    {
      "class_name": "Tomato___Early_blight",
      "crop": "Tomato",
      "condition": "Early blight",
      "healthy": false,
      "confidence": 0.001,
      "probability": 0.001
    },
    {
      "class_name": "Tomato___Septoria_leaf_spot",
      "crop": "Tomato",
      "condition": "Septoria leaf spot",
      "healthy": false,
      "confidence": 0.001,
      "probability": 0.001
    }
  ],
  "latency_ms": 312.4,
  "inference_latency_ms": 280.1,
  "model_names": ["resnet50", "efficientnet_v2_s", "vit_b_16"],
  "caution": "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist.",
  "gradcam_image": "data:image/png;base64,iVBORw0KGgoAAA...",
  "severity": {
    "tier": "moderate",
    "affected_area_pct": 24.5,
    "method": "hsv_foliage_proxy",
    "note": "Heuristic severity estimated from leaf color/lesion proxy rather than pixel-segmented ground truth; confirm symptom spread in person."
  },
  "advisory": {
    "class_name": "Tomato___Late_blight",
    "crop": "Tomato",
    "condition": "Late blight",
    "healthy": false,
    "advisory_mode": "ipm_full",
    "summary": "Tomato Late blight (moderate proxy severity): combine field sanitation, biologicals, and targeted extension-approved active ingredients if threshold is met.",
    "symptoms_to_verify": ["Water-soaked dark green to brown leaf lesions..."],
    "cultural_controls": ["Remove and destroy heavily infected lower foliage..."],
    "organic_biological": ["Copper oxychloride protectant spray..."],
    "chemical_active_ingredients": ["mancozeb", "metalaxyl-m"],
    "prevention": ["Avoid overhead irrigation late in the day."],
    "triage_steps": [],
    "safety_note": "Active ingredients are listed for preliminary IPM guidance only..."
  },
  "weather": null
}
```

### `POST /gradcam`
- **Parameters**: `image` (Multipart File).
- **Response**: Direct image binary with `Content-Type: image/png`.
- **Error**: Returns `501 Not Implemented` if the loaded ensemble includes a dual-backbone fusion model (`fusion_concat` or `fusion_gated`).

### `GET /history`
- **Parameters**: `limit` (Query Int, 1–500, default 50).
- **Response**: List of saved predictions from SQLite database.

### `DELETE /history`
- **Purpose**: Clears all records from the SQLite database and removes any stored uploads.
- **Response**: `{"status": "deleted", "count": 1}`.

---

## 4. Deployment & Local Development Guide

### Local Development (Windows PowerShell — Backend + React Frontend)
AgriScan runs the FastAPI backend (`app/` on `http://127.0.0.1:8000`) and the primary React/TypeScript/Vite/Tailwind frontend (`frontend/` on `http://localhost:8080`). The legacy/fallback vanilla JS UI in `app/static/` remains mounted at `http://127.0.0.1:8000/`.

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

*(Light mode alternative for Terminal 1: set `$env:APP_MODE="light"`, `$env:APP_CHECKPOINTS="runs/b_v2_light_efficientnet_b0/20261202_161620/best.pth"`, and `$env:APP_CALIBRATION="results/stage3/b_v2_light.json"`.)*

### Docker Deployment
```bash
# Build lightweight CPU container without weights
docker build -t agriscan-app:latest .

# Run container with mounted checkpoints and results volumes
docker run -d \
  --name agriscan \
  -p 8000:8000 \
  -v /path/to/runs:/workspace/runs:ro \
  -v /path/to/results:/workspace/results:ro \
  -v /path/to/data:/workspace/data:rw \
  -e APP_DEVICE="cpu" \
  agriscan-app:latest
```

---

## 5. Multi-Language Frontend Architecture
- **Primary React Frontend (`frontend/`)**: Localized strings live in [frontend/src/lib/i18n.ts](../frontend/src/lib/i18n.ts) across English (`en`), Telugu (`te`), and Hindi (`hi`). Every user-facing string is maintained across all three dictionaries, and `frontend/src/lib/agriscan-api.ts` normalizes FastAPI `/predict` and `/history` payloads for `ResultCard`, `GradCamViewer`, `AdvisoryCard`, and `HistoryDrawer`.
- **Legacy/Fallback Static UI (`app/static/`)**: Externalized strings reside in `app/static/strings.json` (`en`/`te`/`hi`), served directly by FastAPI at `http://127.0.0.1:8000/`.
