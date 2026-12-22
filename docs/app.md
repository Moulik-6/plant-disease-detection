# Plant Disease Detection Web Application Documentation

This document describes the design, deployment, calibrated decision thresholds, operation, and verification of the AgriScan plant disease detection web service (`app/`) and its React/TypeScript frontend (`frontend/`).

---

## 1. Safety, Ethics & Dataset Licensing Notice

### Calibration, Operating Points & Measured Field Accuracy
In production (`app/config.yaml`), AgriScan defaults to the **v3 3-family ONNX ensemble** across **102 classes / 27 crops**:
- **Members (`runs/onnx_3fam_v3/`, `479.58 MB` total)**: `effnetv2_s_fp32.onnx` (`384x384`, `81.08 MB`, ImageNet norm) + `dinov2_vitb14_int8.onnx` (`392x392`, `90.00 MB`, ImageNet norm) + `bioclip2_vitl14_int8.onnx` (`224x224`, `308.50 MB`, CLIP norm), with equal weights `[0.333333, 0.333333, 0.333334]`, shorter-edge `crop` preprocessing, and **geometric-mean probability fusion**.
- **Measured v3 Accuracy (`results/v3_ensemble_eval.json`, `results/v3_onnx_parity.json`, `field_test` $N = 4,697$ across 97 field classes)**: **87.06%** PyTorch Top-1 (`0.8393` Macro-F1) and **86.46%** ORT CPU Top-1 (`0.8342` Macro-F1, `96.53%` agreement).
- **OOD Gate (`ood_method: "neg_entropy"`, `results/v3_ensemble_eval.json`)**: `linear_mean_negative_entropy` (`sum(p * log(clip(p, 1e-12, 1.0)))`) achieves **0.8671 AUROC** (`4,697` ID vs `8,063` OOD), defaulting to **`id_cov_90` = `-2.179649`** (`66.89%` OOD rejection at `89.99%` ID coverage; scores below `-2.179649` return `"not_recognised"`).
- **Confidence Statuses (`app/config.yaml`)**: `confident >= 0.60`, `uncertain >= 0.30` (both subject to OOD gating and the hierarchical crop-sum ambiguity guardrail).

*(Legacy 38-class Stage-III `b_v2` reference, preserved in `app/config.v2.yaml`)*: Field accuracy on `manifest_v2` (`N = 1,574`, 33 field classes) is `77.19%` top-1 for the 3-model `b_v2` ensemble (`76.94%` with 2x TTA; `75.54%` for `b_v2` EfficientNetV2-S; `72.05%` for `b_v2_light` EfficientNet-B0) vs. controlled laboratory accuracy (`98.51–99.11%`). Calibration operating points from `results/stage3/b_v2_ensemble.json` and `b_v2_light.json` are summarized below:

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

*(Legacy Note: `app/config.v2.yaml` preserves the Stage-III `b_v2` defaults: `b_v2_*` checkpoints, simplex weights `[0.23103831256354718, 0.3035288108202008, 0.46543287661625204]`, [results/stage3/b_v2_ensemble.json](../results/stage3/b_v2_ensemble.json) with $T = 0.8220$, `confident >= 0.7858`, and `uncertain >= 0.4325`, while light mode uses `b_v2_efficientnet_v2_s` + [results/stage3/b_v2_effnet.json](../results/stage3/b_v2_effnet.json) with $T = 0.9095$, `0.8363`, and `0.4677`. `PlantDiseasePredictor` also auto-loads `"weights"` from `calibration_path` JSON whenever neither explicit `weights` nor `APP_WEIGHTS` is passed and the length matches loaded models.)*

- **Agricultural Decision Warning**: Never apply restricted or expensive fungicides/pesticides based solely on automated screening. Always inspect physical symptoms and consult certified agricultural extension officers before treatment.

### Dataset & PlantWild Non-Commercial Licensing Clause
This repository distributes code, configurations, and manifest CSV metadata (`data/manifest_v2.csv`, `data/manifest_v3.csv`) only (no raw dataset imagery or trained weights): **PlantVillage** is **CC0 1.0**, **PlantDoc** is **CC BY 4.0**, and **PlantWild v1/v2** is **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)**.
- All model checkpoints and ONNX exports fine-tuned or trained on PlantWild (including Stage-II/III and v3 ensembles) inherit non-commercial restrictions.
- You **MUST NOT** use or deploy these model checkpoints in commercial applications or SaaS products, nor publish derived weights, without prior written permission from the original dataset copyright holders.

---

## 2. Configuration & Environment Variables

| Environment Variable | Default (`app/config.yaml`, v3 ONNX) | `APP_MODE=light` Default (v2) | Description |
| :--- | :--- | :--- | :--- |
| `APP_MODE` | `"ensemble"` | `"light"` | Selects v3 3-family ensemble vs. single-model light mode |
| `APP_BACKEND` | `"onnx"` | `"pytorch"` | Inference runtime: `"onnx"` (`CPUExecutionProvider`, v3 default) or `"pytorch"` |
| `APP_ORT_ALLOW_SPINNING` | `false` (`0`) | `false` (`0`) | ORT `session.intra_op.allow_spinning` (`0` prevents multi-session contention) |
| `APP_ORT_INTRA_OP_THREADS` | `4` | `4` | ONNX Runtime CPU intra-op threads |
| `APP_ORT_INTER_OP_THREADS` | `1` | `1` | ONNX Runtime CPU inter-op threads |
| `APP_ONNX_DIR` | `"runs/onnx_3fam_v3"` | `"runs/onnx_3fam_v3"` | Directory containing v3 `.onnx` models and `class_map.json` |
| `APP_ONNX_MODELS` | `effnetv2_s_fp32.onnx`, `dinov2_vitb14_int8.onnx`, `bioclip2_vitl14_int8.onnx` | `[]` | Explicit comma-separated `.onnx` model paths |
| `APP_CHECKPOINTS` | `[]` | `runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth` | Comma-separated `.pth` checkpoint paths (for PyTorch or Grad-CAM) |
| `APP_WEIGHTS` | `[0.333333, 0.333333, 0.333334]` | `null` | Positive ensemble weights (auto-loaded from calibration JSON if unset) |
| `APP_ENSEMBLE_FUSION` | `"geometric"` | `"arithmetic"` | Probability fusion mode: `"geometric"` (v3) or `"arithmetic"` (v2) |
| `APP_PREPROCESS_MODE` | `"crop"` | `"squash"` | `"crop"` (v3 shorter-edge resize + center crop), `"squash"`, or `"auto"` |
| `APP_OOD_METHOD` | `"neg_entropy"` | `"energy"` | OOD gate: `"neg_entropy"` (v3 default), `"energy"`, or `"vim_react"` |
| `APP_OOD_NEG_ENTROPY_THRESHOLD` | `-2.179649` (`id_cov_90`) | `null` | Threshold on linear-mean negative entropy (`< thr` -> `"not_recognised"`) |
| `APP_CALIBRATION` | `results/v3_ensemble_eval.json` | `results/stage3/b_v2_effnet.json` | Calibration JSON loading operating points, temperature, and optional weights |
| `APP_GRADCAM` | `false` | `false` | Load primary PyTorch backbone for Grad-CAM when `APP_BACKEND=onnx` |
| `APP_TTA` | `false` | `false` | Enable 2x horizontal-flip TTA in logit space |
| `APP_UNIFIED_CLASSES` | `ml/configs/labels/unified_classes_v3.yaml` | same | Fallback 102-class / 27-crop taxonomy YAML |
| `APP_CORS_ORIGINS` | `[]` *(disabled)* | `[]` | Comma-separated CORS origins (e.g. `http://localhost:8080,http://127.0.0.1:8080`) |
| `APP_TEMPERATURE` | `1.0` | `0.9095` *(from JSON)* | Explicit temperature scalar override |
| `APP_CONFIDENT_THRESHOLD` | `0.60` | `0.8363` *(Youden $J$)* | Cutoff at or above which status is `"confident"` (`APP_THRESHOLD` alias) |
| `APP_UNCERTAIN_THRESHOLD` | `0.30` | `0.4677` *(keep 90% known)* | Lower cutoff for `"uncertain"`; below this yields `"not_recognised"` |
| `APP_DB` | `"app.db"` | `"app.db"` | SQLite diagnosis history path |
| `APP_DEVICE` | `"cpu"` | `"auto"` | `"auto"`, `"cpu"`, or `"cuda"` |
| `APP_STORE_IMAGES` | `"0"` | `"0"` | Store uploaded images on disk (`1` = enable, `0` = disable) |

---

## 3. API Endpoints Reference

### `GET /health`
- **Purpose**: Readiness and liveness check exposing active mode, inference `backend`, loaded models, normalized ensemble `weights`, calibration thresholds, and OOD configuration (`ood_method`, `ood_threshold`).
- **Response** (`v3 ONNX` default):
```json
{
  "status": "ok",
  "mode": "ensemble",
  "backend": "onnx",
  "device": "cpu",
  "models_loaded": 3,
  "model_names": ["efficientnet_v2_s", "vit_base_patch14_dinov2", "bioclip2_vit_l14"],
  "weights": [0.333333, 0.333333, 0.333334],
  "loaded_models": [
    {
      "architecture": "efficientnet_v2_s",
      "path": "runs/onnx_3fam_v3/effnetv2_s_fp32.onnx"
    },
    {
      "architecture": "vit_base_patch14_dinov2",
      "path": "runs/onnx_3fam_v3/dinov2_vitb14_int8.onnx"
    },
    {
      "architecture": "bioclip2_vitl14",
      "path": "runs/onnx_3fam_v3/bioclip2_vitl14_int8.onnx"
    }
  ],
  "calibration": {
    "temperature": 1.0,
    "threshold": 0.6,
    "confident_threshold": 0.6,
    "uncertain_threshold": 0.3,
    "thresholds": {
      "confident": 0.6,
      "uncertain": 0.3
    },
    "operating_points": {
      "id_cov_90": { "threshold": -2.179649, "id_coverage": 0.899936, "ood_rejection": 0.668858 },
      "id_cov_95": { "threshold": -2.621387, "id_coverage": 0.949968, "ood_rejection": 0.501798 }
    },
    "ood_method": "neg_entropy",
    "ood_threshold": -2.179649,
    "ood_neg_entropy_threshold": -2.179649,
    "source": "results/v3_ensemble_eval.json"
  },
  "temperature": 1.0,
  "threshold": 0.6,
  "confident_threshold": 0.6,
  "uncertain_threshold": 0.3,
  "thresholds": {
    "confident": 0.6,
    "uncertain": 0.3
  }
}
```

### `GET /classes`
- **Purpose**: Returns the full catalog of **102 disease categories** across **27 crops** recognized by the unified v3 model.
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
  - `gradcam` (Form Bool): Whether to compute and return Grad-CAM attention heatmap overlay. In ONNX-only mode without `.pth` checkpoints, returns `gradcam_image: null`, `gradcam_available: false`, and an informative `gradcam_note` cleanly (HTTP 200).
  - `crop` (Optional Form String): `null` / `"auto"` (default) or one of the **27 canonical crops** (e.g. `"Corn (maize)"`, `"Rice"`, `"Tomato"`). When supplied, non-matching crop classes are masked out before final probability normalization and thresholding (`HTTP 400` if unknown).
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
2. **Model weights**:
   - **v3 102-class ONNX bundle (default)**: Place `effnetv2_s_fp32.onnx`, `dinov2_vitb14_int8.onnx`, `bioclip2_vitl14_int8.onnx`, and `class_map.json` (`479.58 MB` total) in `runs/onnx_3fam_v3/` (synced from `s3://plantdoc-checkpoints-results-2026/runs/onnx_3fam_v3/`).
   - **Legacy Stage-III `b_v2` 38-class checkpoints (optional)**: Run `.\download_weights.ps1` to download `v1.0-weights` into `runs/`.
3. **Launch the app**:
   Run `.\start_agriscan.ps1` to start the FastAPI backend (`http://127.0.0.1:8000` with `app/config.yaml` v3 ONNX defaults), start the React/Vite frontend (`http://localhost:8080`), and open the browser automatically:
   ```powershell
   .\start_agriscan.ps1
   ```

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`, v3 ONNX CPU Ensemble)**
```powershell
# Windows PowerShell (for Linux/macOS, use `export VAR=...` and `python -u -m uvicorn ...`)
.\.venv\Scripts\Activate.ps1
$env:APP_CORS_ORIGINS="http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173"
$env:APP_BACKEND="onnx"
$env:APP_ONNX_DIR="runs/onnx_3fam_v3"
$env:APP_CALIBRATION="results/v3_ensemble_eval.json"
$env:APP_ORT_ALLOW_SPINNING="0"
$env:APP_DEVICE="cpu"
.\.venv\Scripts\python.exe -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Frontend (`http://localhost:8080`)**
```powershell
cd frontend
npm.cmd install   # Linux/macOS: npm install
npm.cmd run dev   # Linux/macOS: npm run dev
```

*(Legacy Stage-III `b_v2` / Light mode alternatives: pass `config_path=app/config.v2.yaml` or set `$env:APP_MODE="light"` using `b_v2_efficientnet_v2_s` + `results/stage3/b_v2_effnet.json`.)*

### How to Use
1. **Upload or capture a leaf photo**: Drag and drop an image, click **Choose photo**, or tap **Use camera**, optionally choose a **Crop** (`Auto-detect` or one of 27 crops populated dynamically from `/classes`), then click **Scan Leaf** (or enable **Demo mode** in the header for sample scans).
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
# Build lightweight CPU container (includes results/v3_*.json & results/stage3/*.json; no weights baked in)
docker build -t agriscan-app:latest .

# Run container with mounted runs/onnx_3fam_v3/ bundle and writable data volume
docker run -d \
  --name agriscan \
  -p 8000:8000 \
  -v /path/to/runs:/workspace/runs:ro \
  -v /path/to/data:/workspace/data:rw \
  -e APP_ORT_ALLOW_SPINNING="0" \
  -e APP_DEVICE="cpu" \
  agriscan-app:latest
```

---

## 5. Multi-Language Frontend Architecture
- **Primary React Frontend (`frontend/`)**: Localized strings live in [frontend/src/lib/i18n.ts](../frontend/src/lib/i18n.ts) across English (`en`), Telugu (`te`), and Hindi (`hi`). Every user-facing string is maintained across all three dictionaries, and `frontend/src/lib/agriscan-api.ts` normalizes FastAPI `/predict` and `/history` payloads for `ResultCard`, `GradCamViewer`, `AdvisoryCard`, and `HistoryDrawer`.
- **Legacy/Fallback Static UI (`app/static/`)**: Externalized strings reside in `app/static/strings.json` (`en`/`te`/`hi`), served directly by FastAPI at `http://127.0.0.1:8000/`.
