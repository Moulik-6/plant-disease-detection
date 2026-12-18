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

*(Note: `app/config.yaml` defaults to Stage-III `b_v2`: `b_v2_*` checkpoints, simplex weights `[0.23103831256354718, 0.3035288108202008, 0.46543287661625204]`, [results/stage3/b_v2_ensemble.json](../results/stage3/b_v2_ensemble.json) with $T = 0.8220$, `confident >= 0.7858`, and `uncertain >= 0.4325`, while light mode uses `b_v2_efficientnet_v2_s` + [results/stage3/b_v2_effnet.json](../results/stage3/b_v2_effnet.json) with $T = 0.9095$, `0.8363`, and `0.4677`. `PlantDiseasePredictor` also auto-loads `"weights"` from `calibration_path` JSON whenever neither explicit `weights` nor `APP_WEIGHTS` is passed and the length matches loaded models.)*

- **Agricultural Decision Warning**: Never apply restricted or expensive fungicides/pesticides based solely on automated screening. Always inspect physical symptoms and consult certified agricultural extension officers before treatment.

### Dataset & PlantWild Non-Commercial Licensing Clause
This repository distributes code, configurations, and `data/manifest_v2.csv` metadata only (no raw dataset imagery or trained weights): **PlantVillage** is **CC0 1.0**, **PlantDoc** is **CC BY 4.0**, and **PlantWild v1** is **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**.
- All model checkpoints fine-tuned or trained on PlantWild (including Stage-II/Stage-III mixed runs) inherit non-commercial restrictions.
- You **MUST NOT** use or deploy these model checkpoints in commercial applications or SaaS products, nor publish derived weights, without prior written permission from the original dataset copyright holders.

---

## 2. Configuration & Environment Variables

| Environment Variable | Default (`ensemble` mode) | `APP_MODE=light` Default | Description |
| :--- | :--- | :--- | :--- |
| `APP_MODE` | `"ensemble"` | `"light"` | Selects 3-model ensemble vs. single-model light mode |
| `APP_BACKEND` | `"pytorch"` | `"pytorch"` | Inference runtime: `"pytorch"` or `"onnx"` (`CPUExecutionProvider`) |
| `APP_ORT_ALLOW_SPINNING` | `false` (`0`) | `false` (`0`) | ORT `session.intra_op.allow_spinning` (`0` prevents multi-session contention) |
| `APP_CHECKPOINTS` | `b_v2_*` in `config.yaml` | `runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth` | Comma-separated `.pth` checkpoint paths |
| `APP_WEIGHTS` | `[0.231038, 0.303529, 0.465433]` | `null` | Positive ensemble weights (auto-loaded from calibration JSON if unset) |
| `APP_TTA` | `false` | `false` | Enable 2x horizontal-flip TTA in logit space |
| `APP_CALIBRATION` | `results/stage3/b_v2_ensemble.json` | `results/stage3/b_v2_effnet.json` | Calibration JSON loading `temperature`, `operating_points`, and optional `weights` |
| `APP_ONNX_DIR` | `"runs/onnx"` | `"runs/onnx"` | Directory containing exported `<arch>.onnx` models for `APP_BACKEND=onnx` |
| `APP_ONNX_MODELS` | `[]` | `[]` | Explicit comma-separated `.onnx` paths overriding `APP_ONNX_DIR` |
| `APP_GRADCAM` | `false` | `false` | Load primary PyTorch backbone for Grad-CAM when `APP_BACKEND=onnx` |
| `APP_CORS_ORIGINS` | `[]` *(disabled)* | `[]` | Comma-separated CORS origins (e.g. `http://localhost:8080,http://127.0.0.1:8080`) |
| `APP_TEMPERATURE` | `0.8220` *(from JSON)* | `0.9095` *(from JSON)* | Explicit temperature scalar override |
| `APP_CONFIDENT_THRESHOLD` | `0.7858` *(Youden $J$)* | `0.8363` *(Youden $J$)* | Cutoff at or above which status is `"confident"` (`APP_THRESHOLD` alias) |
| `APP_UNCERTAIN_THRESHOLD` | `0.4325` *(keep 90% known)* | `0.4677` *(keep 90% known)* | Lower cutoff for `"uncertain"`; below this yields `"not_recognised"` |
| `APP_DB` | `"app.db"` | `"app.db"` | SQLite diagnosis history path |
| `APP_DEVICE` | `"auto"` | `"auto"` | `"auto"`, `"cpu"`, or `"cuda"` |
| `APP_STORE_IMAGES` | `"0"` | `"0"` | Store uploaded images on disk (`1` = enable, `0` = disable) |

---

## 3. API Endpoints Reference

### `GET /health`
- **Purpose**: Readiness and liveness check exposing active mode, inference `backend`, loaded checkpoints, normalized ensemble `weights`, fitted temperature, and active status thresholds.
- **Response**:
```json
{
  "status": "ok",
  "mode": "ensemble",
  "backend": "pytorch",
  "device": "cpu",
  "models_loaded": 3,
  "model_names": ["resnet50", "efficientnet_v2_s", "vit_b_16"],
  "weights": [0.231038, 0.303529, 0.465433],
  "loaded_models": [
    {
      "architecture": "resnet50",
      "path": "runs/b_v2_resnet50/20261201_135846/best.pth"
    },
    {
      "architecture": "efficientnet_v2_s",
      "path": "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"
    },
    {
      "architecture": "vit_b_16",
      "path": "runs/b_v2_vit_b_16/20261201_142739/best.pth"
    }
  ],
  "calibration": {
    "temperature": 0.8220114681818518,
    "threshold": 0.7857890243832505,
    "confident_threshold": 0.7857890243832505,
    "uncertain_threshold": 0.43254680336411044,
    "thresholds": {
      "confident": 0.7857890243832505,
      "uncertain": 0.43254680336411044
    },
    "operating_points": {
      "youden_j": { "threshold": 0.7857890243832505 },
      "keep_90_known": { "threshold": 0.43254680336411044 },
      "acc_90_max_cov": { "threshold": 0.7817080954552645 }
    },
    "source": "results/stage3/b_v2_ensemble.json"
  },
  "temperature": 0.8220114681818518,
  "threshold": 0.7857890243832505,
  "confident_threshold": 0.7857890243832505,
  "uncertain_threshold": 0.43254680336411044,
  "thresholds": {
    "confident": 0.7857890243832505,
    "uncertain": 0.43254680336411044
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
  - `crop` (Optional Form String): `null` / `"auto"` (default) or one of the 14 canonical crops (e.g. `"Corn (maize)"`, `"Tomato"`). When supplied, non-matching crop classes are masked out before final probability normalization and thresholding (`HTTP 400` if unknown).
  - `plot_id` (Optional Form String): Optional plot identifier persisted to SQLite history.
  - `lat`, `lon` (Optional Form Float): Optional coordinates for Open-Meteo spray-window & humidity risk (`weather`).
- **Auto-Detect Crop-Sum Ambiguity Guardrail**: In `auto` mode, `PlantDiseasePredictor` computes summed crop probabilities $P(\text{Crop}_k) = \sum_{c \in k} p_c$. If $\arg\max_k P(\text{Crop}_k)$ differs from the Top-1 class's crop OR the top-2 crop margin is `< 0.25` while `status == "confident"`, `status` is downgraded to `"uncertain"`, `needs_crop_confirmation` is set to `true`, and `candidate_crops` returns the top-2 crops so the UI can ask the user to confirm.
- **Response** (`PredictionResponse`, including `crop_filter`, `needs_crop_confirmation`, `candidate_crops`, heuristic `severity` proxy, and grounded `advisory` IPM card):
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
  "crop_filter": null,
  "needs_crop_confirmation": false,
  "candidate_crops": [
    { "crop": "Tomato", "probability": 0.992 },
    { "crop": "Potato", "probability": 0.005 }
  ],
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

## 4. Quickstart, Local Development & Deployment Guide

### Quickstart (Windows PowerShell — Recommended)
AgriScan runs the FastAPI backend (`app/` on `http://127.0.0.1:8000`) and the primary React/TypeScript/Vite/Tailwind frontend (`frontend/` on `http://localhost:8080`). The legacy/fallback vanilla JS UI in `app/static/` remains mounted at `http://127.0.0.1:8000/`.

**Prerequisites**: Python 3.12, Node.js (npm), and Git.

1. **Install dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-app.txt
   cd frontend; npm.cmd install; cd ..
   ```
2. **Download model weights**:
   Run `.\download_weights.ps1` to download the Stage-III `b_v2` ensemble weights from the GitHub [`v1.0-weights`](https://github.com/Moulik-6/plant-disease-detection/releases/tag/v1.0-weights) release and extract them into `runs/`:
   ```powershell
   .\download_weights.ps1
   ```
3. **Launch the app**:
   Run `.\start_agriscan.ps1` to start the FastAPI backend (`http://127.0.0.1:8000`), start the React/Vite frontend (`http://localhost:8080`), and open the browser automatically:
   ```powershell
   .\start_agriscan.ps1
   ```

### Fallback: Manual Two-Terminal Setup (Linux / macOS / Custom)
On Linux/macOS, first install Python & Node dependencies and download/extract the release archive:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-app.txt
(cd frontend && npm install)
curl -L --fail -o agriscan_stage3_b_v2_weights.zip \
  https://github.com/Moulik-6/plant-disease-detection/releases/download/v1.0-weights/agriscan_stage3_b_v2_weights.zip
tar -xf agriscan_stage3_b_v2_weights.zip && rm agriscan_stage3_b_v2_weights.zip
```

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`, Stage-III `b_v2` Ensemble)**
```powershell
# Windows PowerShell (for Linux/macOS, use `export VAR=...` and `python -u -m uvicorn ...`)
.\.venv\Scripts\Activate.ps1
$env:APP_CORS_ORIGINS="http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173"
$env:APP_CHECKPOINTS="runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth"
$env:APP_WEIGHTS="0.23103831256354718,0.3035288108202008,0.46543287661625204"
$env:APP_CALIBRATION="results/stage3/b_v2_ensemble.json"
$env:APP_DEVICE="cpu"
.\.venv\Scripts\python.exe -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Frontend (`http://localhost:8080`)**
```powershell
cd frontend
npm.cmd install   # Linux/macOS: npm install
npm.cmd run dev   # Linux/macOS: npm run dev
```

*(Light mode alternative for Terminal 1: set `$env:APP_MODE="light"` using `app/config.yaml`'s default `b_v2_efficientnet_v2_s` + `results/stage3/b_v2_effnet.json`, or pass `$env:APP_CHECKPOINTS="runs/b_v2_light_efficientnet_b0/20261202_161620/best.pth"` and `$env:APP_CALIBRATION="results/stage3/b_v2_light.json"` for the EfficientNet-B0 benchmark.)*

### How to Use
1. **Upload or capture a leaf photo**: Drag and drop an image, click **Choose photo**, or tap **Use camera**, optionally choose a **Crop** (`Auto-detect` or one of 14 crops), then click **Scan Leaf** (or enable **Demo mode** in the header for sample scans).
2. **Read the calibrated confidence tier**:
   - **Confident**: High calibrated confidence; shows crop, condition, and full IPM recommendations.
   - **Uncertain**: Moderate confidence or cross-crop ambiguity (`needs_crop_confirmation = true`, showing clickable top-2 candidate crop buttons to re-scan with a crop filter); displays a warning banner and safe triage steps without chemical sprays.
   - **Not recognised**: Below the recognition threshold, or rejected pre-inference by the **Quality Gate** (too dark, overexposed, blurry) or **Plant Gate** (blank, document/screenshot, flat green UI graphic, non-foliage) with retake tips.
3. **Inspect results, Grad-CAM, IPM advisory, language & history**:
   - Check the **Top 3 differential diagnoses** bars in `ResultCard`.
   - Toggle the **Grad-CAM viewer** between **Slider** and **Side by side** modes to inspect model attention regions.
   - Review the **IPM field advisory** (`AdvisoryCard`: summary, safe triage steps, symptoms to verify, cultural/organic/chemical controls, prevention, and safety note).
   - Switch between **EN / TE / HI** in the header to translate the UI and standard Quality Gate / Plant Gate messages dynamically (a subtle note indicates when disease-specific IPM card text remains in English).
   - Open the **History** drawer from the header to review or clear previous scans.

### Production Audit & ONNX Tooling
- **ONNX Export & CPU Benchmark**: Export static `(1, 3, 224, 224)` ONNX models with `.\.venv\Scripts\python.exe -u scripts/export_onnx.py` (writes `runs/onnx/*.onnx` + `runs/onnx/manifest.json`) and benchmark PyTorch vs. ONNX Runtime CPU latency via `.\.venv\Scripts\python.exe -u scripts/benchmark_onnx_vs_pytorch.py` or `scripts/paper_audits/run_r4_audit.py`. Under P-core pinned (`0x0F`, `intra_op=4`, `allow_spinning=0`), FP32 ONNX runs in **371.38 ms** (3-model, **1.34x** over PyTorch `497.69 ms`, `6.77e-7` max logit diff / 0 flips), **108.44 ms** (2-CNN), and **318.49 ms** (`Eff+ViT`).
- **4-Layer Production Audit**: Run `.\.venv\Scripts\python.exe -u scripts/audit_production.py` to audit training–serving parity across all 38 classes, `0..37` checkpoint/advisory index equality, `pv_clean_test` 14×14 cross-crop errors, and multi-crop perturbation/gate stress tests (saved to `results/stage3/production_audit.json`).

### Docker Deployment
```bash
# Build lightweight CPU container (includes results/stage3/*.json; no weights baked in)
docker build -t agriscan-app:latest .

# Run container with mounted checkpoints and writable data volume
docker run -d \
  --name agriscan \
  -p 8000:8000 \
  -v /path/to/runs:/workspace/runs:ro \
  -v /path/to/data:/workspace/data:rw \
  -e APP_CALIBRATION="/workspace/results/stage3/b_v2_ensemble.json" \
  -e APP_ORT_ALLOW_SPINNING="0" \
  -e APP_DEVICE="cpu" \
  agriscan-app:latest
```

---

## 5. Multi-Language Frontend Architecture
- **Primary React Frontend (`frontend/`)**: Localized strings live in [frontend/src/lib/i18n.ts](../frontend/src/lib/i18n.ts) across English (`en`), Telugu (`te`), and Hindi (`hi`). Every user-facing string is maintained across all three dictionaries, and `frontend/src/lib/agriscan-api.ts` normalizes FastAPI `/predict` and `/history` payloads for `ResultCard`, `GradCamViewer`, `AdvisoryCard`, and `HistoryDrawer`.
- **Legacy/Fallback Static UI (`app/static/`)**: Externalized strings reside in `app/static/strings.json` (`en`/`te`/`hi`), served directly by FastAPI at `http://127.0.0.1:8000/`.
