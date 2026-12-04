# AgriScan: Cross-Domain Plant Leaf Disease Detection & Diagnosis

A deep learning research pipeline and full-stack web application investigating real-world domain shifts in automated agricultural diagnosis across 38 crop-disease categories. While standard computer vision models achieve near-perfect accuracy on controlled laboratory datasets, their diagnostic performance degrades drastically when deployed in complex agricultural environments. This repository implements unified data harmonization across laboratory and field datasets (PlantVillage, PlantDoc, PlantWild), perceptual-hash near-duplicate leakage clustering, multi-backbone architectures (ResNet-50, EfficientNetV2-S, Vision Transformer ViT-B/16, EfficientNet-B0 light mode, and late-fusion architectures), calibrated probability ensembling, a 5-stage FastAPI diagnosis & IPM advisory service (`app/`), and a React/TypeScript/Vite/Tailwind frontend (`frontend/`).

---

## Key Experimental Results

### Stage-III (`b_v2`) Results (`results/stage3/`)

Stage-III trains Regime B v2 models on `data/manifest_v2.csv` (`75,425` rows) and evaluates on the locked `pv_clean_test` (`1,342`), `field_test` (`1,574`), and `other_pool` (`10,970`) partitions:

| Model / Run | `pv_clean` Top-1 (1,342 imgs) | `field_test` Top-1 (1,574 imgs) [95% CI] | Macro-F1 | Pre-Cal ECE | Unknown &ge; 0.9 | PlantDoc Top-1 (362 imgs) | PlantWild Top-1 (1,212 imgs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 (`b_v2_resnet50`) | 98.73% | 73.63% [71.29, 75.96] | 0.7298 | 0.0424 | 6.09% | 82.32% | 71.04% |
| EfficientNetV2-S (`b_v2_efficientnet_v2_s`) | 99.03% | 75.54% [73.36, 77.76] | 0.7576 | 0.0565 | 3.63% | 80.11% | 74.17% |
| ViT-B/16 (`b_v2_vit_b_16`) | 98.81% | 74.52% [72.36, 76.90] | 0.7377 | 0.0371 | 6.39% | 82.04% | 72.28% |
| **3-Model Ensemble (`b_v2_ensemble`)** | **99.11%** | **77.19%** [74.95, 79.46] | **0.7690** | 0.0793 *(weighted)* | 2.14% | **84.25%** | **75.08%** |
| **3-Model Ensemble + 2x TTA (`b_v2_ensemble_tta`)** | **99.11%** | 76.94% [74.68, 79.36] | 0.7679 | 0.0788 | **1.97%** | **84.25%** | 74.75% |
| Light (`b_v2_light_efficientnet_b0`) | 98.51% | 72.05% [69.76, 74.42] | 0.7145 | 0.0435 | 4.88% | 80.66% | 69.47% |
| Ablation: No Phone Aug (`b_v2_ablation_no_phone`, EffNetV2-S) | 99.33% | 73.95% [71.65, 76.23] | 0.7397 | 0.0568 | 2.97% | 78.45% | 72.61% |
| Ablation: No EMA / CutMix (`b_v2_ablation_no_ema_cutmix`, EffNetV2-S) | 99.33% | 72.17% [69.66, 74.65] | 0.7209 | 0.0421 | 6.40% | 76.24% | 70.96% |

### Stage-II Cross-Regime Benchmark (`results/stage2/summary_table.csv`)

The table below summarizes all 22 Stage-II evaluated runs from [results/stage2/summary_table.csv](results/stage2/summary_table.csv) (`95% CI` shown where present).

| Training Regime | Model / Run | `pv_clean` Top-1 (1,342 imgs) | `field_test` Top-1 (1,574 imgs) [95% CI] | Macro-F1 | ECE | Unknown &ge; 0.9 | PlantDoc Top-1 (362 imgs) | PlantWild Top-1 (1,212 imgs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Originals (Stage-I PV-Only)** | ResNet-50 | 99.9% | 14.9% [13.0, 16.9] | 0.146 | 0.657 | 43.7% | 18.8% | 13.8% |
| | EfficientNetV2-S | 99.9% | 14.9% [13.0, 16.9] | 0.146 | 0.713 | 58.4% | 17.4% | 14.1% |
| | ViT-B/16 | 99.7% | 15.4% [13.5, 17.3] | 0.154 | 0.582 | 30.5% | 17.7% | 14.7% |
| | **3-Model Ensemble** | 99.9% | **16.2%** [14.3, 18.3] | 0.162 | 0.480 | 15.5% | 20.2% | 15.0% |
| **A. PV-Only (New Pipeline)** | ResNet-50 | 100.0% | 16.7% [14.8, 18.7] | 0.165 | 0.677 | 55.1% | 21.5% | 15.3% |
| | EfficientNetV2-S | 99.6% | 15.9% [13.9, 17.8] | 0.165 | 0.685 | 58.1% | 18.8% | 15.0% |
| | ViT-B/16 | 99.9% | 17.2% [15.3, 19.2] | 0.173 | 0.610 | 42.5% | 21.8% | 15.8% |
| | **3-Model Ensemble** | 100.0% | **18.6%** [16.4, 20.6] | 0.195 | 0.391 | 9.1% | 23.8% | 17.0% |
| **A + Field Augmentation** | ResNet-50 | 100.0% | 19.1% | 0.177 | 0.418 | 12.8% | 24.6% | 17.4% |
| **B. Mixed (PV + Field)** | ResNet-50 | 99.3% | 71.9% [69.4, 74.3] | 0.719 | 0.041 | 10.7% | 79.3% | 69.6% |
| | EfficientNetV2-S | 99.3% | 73.0% [70.7, 75.4] | 0.727 | 0.073 | 10.1% | 77.6% | 71.6% |
| | ViT-B/16 | 98.7% | 71.0% [68.5, 73.5] | 0.701 | 0.049 | 7.6% | 77.1% | 69.1% |
| | EffNetV2-S + ViT-B/16 Ensemble | 99.7% | 74.8% | 0.742 | 0.045 | 4.3% | 80.4% | 73.1% |
| | **3-Model Ensemble** | 99.8% | **75.6%** [73.2, 78.0] | **0.751** | 0.049 | 3.9% | 82.9% | 73.4% |
| **C. Fine-Tune (PV &rarr; Field)** | ResNet-50 | 99.6% | 69.6% [67.1, 72.0] | 0.691 | 0.040 | 7.1% | 79.0% | 66.7% |
| | EfficientNetV2-S | 99.7% | 69.4% [67.0, 71.8] | 0.686 | 0.046 | 5.3% | 75.1% | 67.7% |
| | ViT-B/16 | 99.6% | 70.2% [67.8, 72.8] | 0.699 | 0.041 | 6.5% | 78.2% | 67.8% |
| | **3-Model Ensemble** | 100.0% | **74.3%** [72.0, 76.8] | 0.740 | 0.083 | 2.1% | 82.9% | 71.8% |
| **D. Late Fusion** | Fusion Concat | 99.5% | 74.3% | 0.741 | 0.064 | 17.0% | 79.0% | 72.9% |
| | Fusion Gated | 99.6% | 73.1% | 0.729 | 0.076 | 12.4% | 78.2% | 71.6% |
| **E. Leave-One-Source-Out (EffNet)** | Held-Out PlantWild (PV + PlantDoc) | 99.6% | 53.6% | 0.485 | 0.266 | 12.5% | 75.7% | 47.0% |
| | Held-Out PlantDoc (PV + PlantWild) | 99.6% | 70.3% | 0.707 | 0.086 | 10.0% | 70.4% | 70.3% |

### Summary Highlights & Evaluation Characteristics
- **Partition Size & Intervals**: Held-out `field_test` contains **1,574 images** across **1,396** perceptual-hash `group_id` clusters and **33 of 38** classes; `pv_clean_test` has **1,342** images. Reported confidence intervals are 95% group-cluster bootstrap intervals (`seed = 42`). Mixed training (**B**) is 0.3-1.0 points lower than the originals and **C** on `pv_clean_test` (4-13 of 1,342 images), about the size of the &plusmn;0.5 point sampling margin of that test set.
- **Paired Differences (first-named minus second-named model, `field_test`)**: Field augmentation alone adds **+2.4 pp [+0.6, +4.0]**, whereas mixed training with field data jumps **+52.8 pp [+49.7, +55.8]** over field-augmented PV-only training. On `B` vs `C`, mixed training outperforms fine-tuning on EfficientNetV2-S (**+3.6 pp [+1.3, +6.0]**) and ResNet-50 (**+2.3 pp [+0.4, +4.2]**) and is comparable on ViT-B/16 (**+0.8 pp [-1.1, +2.7]**). The 3-model ensemble outperforms EfficientNetV2-S by **+2.6 pp [+1.2, +4.0]**; late fusion does not beat averaging the same two backbones (concat -0.5 pp [-1.7, +0.7]; gated -1.7 pp [-3.0, -0.3]); concat beats EfficientNetV2-S alone by +1.3 pp [+0.4, +2.2].
- **Source Held-Out (`EfficientNetV2-S`)**: Without PlantWild (**1,843** PlantDoc field training images), accuracy is **75.7%** on PlantDoc and **47.0%** on held-out PlantWild; without PlantDoc (about **5,256** PlantWild field training images), held-out PlantDoc (**362** images, 95% interval about &plusmn;4.7 points) is **70.4%** and PlantWild is **70.3%**. Because the two runs differ in training size and source difficulty (every model scores higher on PlantDoc), source and amount cannot be separated.
- **Calibration & Unknown Rejection**:
  - **Stage-III (`b_v2_ensemble.json`)**: Simplex weights `[0.2310, 0.3035, 0.4654]` with temperature scaling ($T = 0.8220$) lower `field_test` ECE from **0.0793 &rarr; 0.0259** (MSP AUROC **0.7469**). Operating points on `field_test` / `unknown_test`: Youden-$J$ **0.7858** &rarr; **59.34%** coverage / **92.08%** accepted accuracy / **75.95%** unknown rejected; Keep-90% **0.4325** &rarr; **90.98%** / **81.15%** / **31.72%**; Acc-90% **0.7817** &rarr; **59.72%** / **92.02%** / **75.60%**. With 2x TTA (`b_v2_ensemble_tta.json`, $T = 0.8201$), `field_test` ECE drops from **0.0788 &rarr; 0.0230** (MSP AUROC **0.7465**; Youden-$J$ **0.7677** &rarr; **62.13%** coverage / **91.82%** accepted accuracy / **73.57%** unknown rejected).
  - **Stage-III Light (`b_v2_light.json`, `EfficientNet-B0`)**: Temperature scaling ($T = 0.8934$) lowers `field_test` ECE from **0.0435 &rarr; 0.0305** (MSP AUROC **0.7040**; Youden-$J$ **0.7095** &rarr; **61.69%** coverage / **87.74%** accepted accuracy / **68.59%** unknown rejected).
  - **Stage-II Reference (`b_ensemble.json` / `b_effnet.json`)**: Temperature scaling lowers `field_test` ECE from **0.0733 &rarr; 0.0389** ($T = 1.0675$, AUROC **0.6868**) for EfficientNetV2-S and **0.0487 &rarr; 0.0269** ($T = 0.9078$, AUROC **0.7620**) for the 3-model Stage-II ensemble.
- Detailed tables, Stage-III ablations, calibration breakdowns, CPU latency profiling, and source provenance are in [docs/results.md](docs/results.md).

---

## Repository Layout

```
plant-disease-detection/
├── app/                               # FastAPI 5-stage inference API, SQLite history, & legacy static UI
│   ├── knowledge/                     # Grounded 38-class active-ingredient IPM cards (ipm_cards.yaml)
│   ├── static/                        # Legacy/fallback vanilla JS/HTML/CSS UI (served at /)
│   ├── config.yaml                    # Default app settings (overridable via APP_* env vars)
│   ├── main.py                        # FastAPI endpoints (/health, /classes, /predict, /gradcam, /history, /feedback)
│   ├── pipeline.py                    # 5-stage pipeline (quality -> plant gate -> predictor -> severity -> advisory)
│   └── predictor.py                   # Calibrated ensemble inference & Grad-CAM generation
├── frontend/                          # Primary React / TypeScript / Vite / Tailwind UI (http://localhost:8080)
│   ├── public/                        # AgriScan green-leaf favicon.svg & robots.txt
│   └── src/                           # TanStack Start routes, API normalizer, localized UI (en/te/hi)
├── data/                              # Raw image datasets & manifests (git-ignored)
├── ml/
│   ├── configs/                       # Configuration files
│   │   ├── experiment/                # Experiment presets (base, a_pv_only, b_mixed, c_finetune)
│   │   ├── labels/                    # Category taxonomy (unified_classes.yaml)
│   │   └── mappings/                  # Cross-source alignment mappings (plantdoc_map, plantwild_map)
│   ├── src/                           # Core model and data library
│   │   ├── datasets.py                # Manifest-driven PyTorch dataset loaders & transforms
│   │   ├── models.py                  # Backbone factory (ResNet-50, EfficientNetV2-S, ViT-B/16)
│   │   ├── fusion.py                  # Multi-backbone fusion models (concat and gated fusion)
│   │   ├── model_zoo.py               # Unified model instantiation and checkpoint loading
│   │   ├── sampling.py                # Domain-balanced batch sampling (field_fraction)
│   │   ├── utils.py                   # Configuration parsers and metrics helpers
│   │   └── dataset.py                 # Legacy stratified split (retained for manifest generation)
│   ├── data/                          # Manifest generation and preprocessing
│   │   ├── build_manifest.py          # Unified multi-source manifest builder & pHash clustering
│   │   ├── make_cache.py              # Pre-resized image caching tool
│   │   └── sources/                   # Dataset adapters (plantwild.py)
│   ├── analysis/                      # Diagnostic and evaluation utilities
│   │   ├── gradcam.py                 # Grad-CAM attention visualizations
│   │   ├── leakage_check.py           # Perceptual hash near-duplicate auditor
│   │   ├── analyze_plantdoc.py        # PlantDoc split and diagnostic inspector
│   │   ├── eval_plantdoc.py           # PlantDoc standalone evaluation
│   │   └── benchmark_latency.py       # Single-image CPU inference latency profiler
│   ├── legacy/                        # Archived Stage-I pipeline and presets
│   ├── checkpoints/                   # Checkpoint storage directory (git-ignored)
│   ├── train.py                       # Unified training pipeline
│   ├── evaluate.py                    # Multi-run evaluation & ensembling suite
│   └── requirements.txt               # Production Python dependencies
├── results/                           # Tracked evaluation metrics & reports
│   ├── README.md                      # Index of tracked result files
│   ├── stage1/                        # Archived Stage-I evaluation metrics & latency
│   ├── stage2/                        # Stage-II evaluation outputs & comparison tables
│   └── stage3/                        # Stage-III (b_v2) calibration, TTA, ablations & error analysis
├── scripts/                           # Execution scripts & infrastructure guides
│   ├── run_queue.sh                   # Queue runner reading experiment specs from file
│   ├── queues/                        # Experiment queue text files (stage2_main.txt)
│   └── aws_setup.md                   # Cloud GPU provisioning and execution guide
├── docs/                              # Architecture, app, methodology & results documentation
│   ├── PROJECT_STATE.md               # Current verified project status
│   ├── app.md                         # FastAPI & web application documentation
│   ├── data.md                        # Dataset harmonization, schema, and split design
│   ├── methodology.md                 # Training configurations, precision, and metrics
│   ├── reproduce.md                   # Step-by-step reproduction guide
│   └── results.md                     # Comprehensive Stage-II & Stage-III result tables
├── tests/                             # Unit & API tests with synthetic data
├── download_weights.ps1               # Downloads Stage-III b_v2 weights from GitHub Release v1.0-weights
├── start_agriscan.ps1                 # One-click Windows launcher (FastAPI :8000 + React :8080)
├── requirements-app.txt               # Web app runtime Python dependencies
├── requirements-dev.txt               # Development dependencies (pytest, ruff)
├── NOTICE.md                          # Dataset licenses and redistribution warnings
├── LICENSE                            # MIT License for source code
└── README.md
```

---

## Web App Quickstart (Backend + React Frontend)

AgriScan serves a FastAPI backend (`app/` at `http://127.0.0.1:8000`) and a React/TypeScript/Vite/Tailwind frontend (`frontend/` at `http://localhost:8080`). The legacy vanilla JS UI in `app/static/` also remains mounted at `http://127.0.0.1:8000/`.

### Prerequisites
- **Python 3.12**
- **Node.js (npm)**
- **Git**

### 1. Clone & Install Dependencies (Windows PowerShell)
```powershell
git clone https://github.com/Moulik-6/plant-disease-detection.git
cd plant-disease-detection

# Create and activate virtual environment, then install app dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-app.txt

# Install frontend dependencies
cd frontend
npm.cmd install
cd ..
```
*(Optional: if you also plan to run ML training or evaluation scripts, install `ml/requirements.txt` and `requirements-dev.txt`.)*

### 2. Download Model Weights
Run the helper script to fetch the Stage-III `b_v2` ensemble weights from the GitHub [`v1.0-weights`](https://github.com/Moulik-6/plant-disease-detection/releases/tag/v1.0-weights) release and extract them into `runs/`:
```powershell
.\download_weights.ps1
```

### 3. Launch the App
Run the one-click launcher to start the FastAPI backend (`http://127.0.0.1:8000`), start the React/Vite frontend (`http://localhost:8080`), and open the browser automatically:
```powershell
.\start_agriscan.ps1
```

### Fallback: Manual Two-Terminal Setup (Linux / macOS / Custom)
If you prefer manual terminals or are on Linux/macOS:

1. **Install dependencies & download weights**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-app.txt
   (cd frontend && npm install)

   curl -L --fail -o agriscan_stage3_b_v2_weights.zip \
     https://github.com/Moulik-6/plant-disease-detection/releases/download/v1.0-weights/agriscan_stage3_b_v2_weights.zip
   tar -xf agriscan_stage3_b_v2_weights.zip && rm agriscan_stage3_b_v2_weights.zip
   ```
2. **Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**:
   - **Windows PowerShell**:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     $env:APP_CORS_ORIGINS="http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173"
     $env:APP_CHECKPOINTS="runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth"
     $env:APP_CALIBRATION="results/stage3/b_v2_ensemble.json"
     $env:APP_DEVICE="cpu"
     .\.venv\Scripts\python.exe -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000
     ```
   - **Linux / macOS (bash)**:
     ```bash
     source .venv/bin/activate
     export APP_CORS_ORIGINS="http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173"
     export APP_CHECKPOINTS="runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth"
     export APP_CALIBRATION="results/stage3/b_v2_ensemble.json"
     export APP_DEVICE="cpu"
     python -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000
     ```
3. **Terminal 2 — React Frontend (`http://localhost:8080`)**:
   ```bash
   cd frontend
   npm run dev   # Windows PowerShell: npm.cmd run dev
   ```
   Then open `http://localhost:8080` in your browser (uses `VITE_API_BASE_URL`, defaulting to `http://localhost:8000`; see [docs/app.md](docs/app.md) and [frontend/README.md](frontend/README.md)).

### How to Use AgriScan
1. **Upload & Scan**: Drop a leaf photo onto the upload card (or click **Choose photo** / **Use camera**), then click **Scan Leaf**. *(You can also toggle **Demo mode** in the header to test the UI with sample scans if the backend is offline.)*
2. **Read the Confidence Tier**: Check the status banner and confidence gauge:
   - **Confident**: High calibrated probability ($p_{\max} \ge 0.7858$); shows predicted crop, condition, and full IPM guidance.
   - **Uncertain**: Moderate probability ($0.4325 \le p_{\max} < 0.7858$); shows a low-confidence warning and safe triage steps without chemical sprays.
   - **Not recognised**: Either low calibrated probability ($p_{\max} < 0.4325$) or rejected pre-inference by the **Quality Gate** (too dark, overexposed, or blurry) or **Plant Gate** (blank, document/screenshot, or insufficient foliage), with actionable retake guidance.
3. **Explore Diagnostics & History**:
   - Inspect the **Top 3 differential diagnoses** probability bars.
   - Toggle the **Grad-CAM viewer** between **Slider** and **Side by side** to compare the original photo against the model attention heatmap.
   - Review the **IPM field advisory** (summary, safe triage steps, symptoms to verify, cultural controls, organic/biological options, active ingredients when severity warrants, prevention, and safety note).
   - Switch UI languages dynamically via **EN / TE / HI** in the header (standard UI, Quality Gate, and Plant Gate messages localize immediately; disease-specific card text stays in English with a subtle note).
   - Click the **History** icon in the header to review or clear past scans.

---

## ML Pipeline Quick Start (Training & Evaluation)

### 1. Environment Setup
```bash
# Create and activate virtual environment (if not already created)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install ML and dev dependencies
pip install -r ml/requirements.txt
pip install -r requirements-dev.txt
```

### 2. Download Datasets
Place the extracted datasets under `data/`:
- **PlantVillage**: `data/plantvillage_dataset/color/` (38 subdirectories)
- **PlantDoc**: `data/plantdoc/PlantDoc-Dataset/` (`train/` and `test/` folders)
- **PlantWild v1**: `data/plantwild/plantwild/` (class subfolders and `url_record.json`)

### 3. Generate Unified Manifest
Generate `data/manifest.csv` with perceptual hash cluster deduplication:
```bash
python ml/data/build_manifest.py
```

### 4. Train an Experiment
Train ResNet-50 under the mixed field-laboratory regime:
```bash
python ml/train.py --exp ml/configs/experiment/b_mixed.yaml --set model.architecture=resnet50
```

### 5. Evaluate Runs
Evaluate across clean laboratory and field partitions:
```bash
python ml/evaluate.py --run runs/b_mixed_resnet50/<timestamp>
```

---

## Stage-II Reproduction Workflow

To replicate all 9 core experiments across ResNet-50, EfficientNetV2-S, and ViT-B/16:

1. **Pre-Cache Resized Images (Optional for Speed)**:
   ```bash
   python ml/data/make_cache.py --manifest data/manifest.csv --out data/cache_224
   ```

2. **Execute Full Experiment Queue**:
   Launch the automated queue runner which trains all combinations, excludes heavy optimizer states during S3 sync, and respects per-run timeouts:
   ```bash
   export S3_BUCKET="<your-bucket-name>"
   chmod +x scripts/run_queue.sh
   ./scripts/run_queue.sh scripts/queues/stage2_main.txt
   ```

3. **Consolidated Multi-Run Evaluation & Ensembling**:
   Score all completed runs and generate comparison tables:
   ```bash
   python ml/evaluate.py \
       --run runs/a_pv_only_*/* runs/b_mixed_*/* runs/c_finetune_*/* \
       --ensemble \
       --out results/stage2_consolidated/
   ```

Detailed command listings and parameter overrides are documented in [docs/reproduce.md](file:///c:/Major%20Project/plant-disease-detection/docs/reproduce.md).

---

## Limitations

1. **Shared Field Sources (`field_test` vs. Field Train)**: Held-out `field_test` images are drawn from the same web field collections (`plantdoc`, `plantwild`) as the field training split. While `group_id` perceptual-hash clustering prevents near-duplicates from leaking across splits, shared photographic and source collection biases remain.
2. **No Non-Plant Imagery in Unknown Set**: The open-set `other_pool` evaluation partition contains other crops and plant diseases outside the 38-class taxonomy, with **no non-plant images** (e.g., soil, hands, or indoor objects); rejection rates reflect out-of-taxonomy plant filtering rather than general non-plant rejection.
3. **Incomplete Field Class Coverage (33 of 38 Classes)**: Only 33 of the 38 unified disease categories have real-world field images across PlantDoc and PlantWild; the remaining 5 classes exist exclusively in PlantVillage laboratory captures.
4. **Web Image Label Noise**: Field samples scraped from online sources contain annotation noise, visual ambiguity between related disorders, and multi-leaf backgrounds.
5. **PlantWild v1 Licensing**: PlantWild v1 is licensed CC BY-NC-ND 4.0; it is unclear whether trained weights count as derivatives; the weights are kept private unless the dataset authors or the project guide permit otherwise.
6. **Single Training Run per Configuration**: Every configuration was trained once, so confidence intervals cover test-set sampling rather than training randomness.
7. **`A + field_aug` Scope**: `A + field augmentation` was run only for ResNet-50.
8. **Post-Hoc Configuration Selection**: Hyper-parameters and epochs were chosen on validation sets only, but the deployed configuration was chosen after seeing test numbers (a mild selection effect).

---

## Licensing & Dataset Attributions

- **Code License**: The source code of this repository is distributed under the [MIT License](LICENSE).
- **Dataset Notices & Restrictions**:
  - **PlantWild v1**: Licensed under **CC BY-NC-ND 4.0** (Attribution-NonCommercial-NoDerivatives); it is unclear whether trained weights count as derivatives, so weights are kept private unless the dataset authors or the project guide permit otherwise.
  - **PlantVillage & PlantDoc**: Terms must be verified prior to redistribution.
  - Review [NOTICE.md](NOTICE.md) for full licensing terms and constraints.

---

## Citations & References

- **PlantVillage**: Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.
- **PlantDoc**: Singh, A. K., Ganapathysubramanian, B., Sarkar, S., & Singh, A. (2019). *PlantDoc: A Dataset for Collaborative Computer Vision Applications in Agriculture.* ACM COMPASS.
- **Grad-CAM**: Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* IEEE ICCV.
- **EfficientNetV2**: Tan, M., & Le, Q. V. (2021). *EfficientNetV2: Smaller Models and Faster Training.* ICML.
- **Vision Transformer**: Dosovitskiy, A., et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR.
