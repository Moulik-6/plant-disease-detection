# AgriScan Frontend

Mobile-first **React + TypeScript + TanStack Start + Vite + Tailwind CSS** web client (`http://localhost:8080`) for **AgriScan** plant disease screening, differential diagnosis, Grad-CAM explainability, and IPM field advisories. Connects to the FastAPI backend (`app/` on `http://127.0.0.1:8000`) via `VITE_API_BASE_URL` (default `http://localhost:8000` in `frontend/.env`).

> **Legacy / Fallback UI**: FastAPI also continues to serve the static vanilla JS/HTML/CSS UI in `../app/static/` at `http://127.0.0.1:8000/` as a fallback.

## Features

- **Header**: AgriScan green-leaf logo, live backend status badge (`GET /health`), language switcher (`EN`, `TE`, `HI` via `src/lib/i18n.ts`), Demo Mode toggle, and History drawer (`GET /history`, `DELETE /history`).
- **Upload Zone**: Drag-and-drop or camera file input with instant preview, an optional **Crop** selector (`Auto-detect` + 14 canonical crops), and a **Scan Leaf** action posting `multipart/form-data` (`image`, `gradcam=true`, optional `crop`) to `POST /predict`.
- **Diagnosis Result Card**: Color-coded confidence tier banner (`confident`, `uncertain`, `not_recognised`), crop and condition display (with filtered badge when crop-conditioned), interactive candidate-crop confirmation buttons when `needsCropConfirmation` triggers, latency badge, confidence gauge, and Top 3 differential diagnoses (`crop · condition` + calibrated percentages).
- **Interactive Grad-CAM Viewer**: Before/after comparison slider and side-by-side view comparing the uploaded leaf photo with the returned Grad-CAM heatmap.
- **IPM Field Advisory Card**: Low-confidence warnings, advisory `summary`, `symptoms_to_verify`, safe `triage_steps`, `cultural_controls`, `organic_biological`, severity-gated `chemical_active_ingredients`, `prevention`, and `safety_note` / `caution` guidance.

## Running Locally (Windows PowerShell)

Run the FastAPI backend and the React frontend in two terminals from the repository root:

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`, Stage-III `b_v2` Ensemble)**
```powershell
.\.venv\Scripts\Activate.ps1
$env:APP_CORS_ORIGINS="http://localhost:8080,http://127.0.0.1:8080"
$env:APP_CHECKPOINTS="runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth"
$env:APP_WEIGHTS="0.23103831256354718,0.3035288108202008,0.46543287661625204"
$env:APP_CALIBRATION="results/stage3/b_v2_ensemble.json"
$env:APP_ORT_ALLOW_SPINNING="0"
.\.venv\Scripts\python.exe -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Frontend (`http://localhost:8080`)**
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:8080` in your browser. (Set `$env:VITE_API_BASE_URL="http://127.0.0.1:8000"` in Terminal 2 before `npm.cmd run dev` if you prefer `127.0.0.1` over `localhost`.)

## Verification

```powershell
cd frontend
npx tsc --noEmit
npm.cmd test
npm.cmd run build
```
