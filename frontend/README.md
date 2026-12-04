# AgriScan Frontend

Mobile-first React + TanStack Start web client for **AgriScan** plant disease screening, differential diagnosis, Grad-CAM explainability, and IPM field advisories. Connects to the FastAPI backend via `VITE_API_BASE_URL` (default `http://localhost:8000`).

## Features

- **Header**: AgriScan logo, live backend status badge (`GET /health`), language switcher (`EN`, `TE`, `HI`), Demo Mode toggle, and History drawer (`GET /history`, `DELETE /history`).
- **Upload Zone**: Drag-and-drop or camera file input with instant preview and a **Scan Leaf** action posting `multipart/form-data` (`image` + `gradcam=true`) to `POST /predict`.
- **Diagnosis Result Card**: Color-coded confidence tier banner (`confident`, `uncertain`, `not_recognised`), crop and condition display, latency badge, confidence gauge, and Top 3 differential diagnoses.
- **Interactive Grad-CAM Viewer**: Before/after comparison slider and side-by-side view comparing the uploaded leaf photo with the Grad-CAM heatmap.
- **IPM Field Advisory Card**: Confidence/triage warnings, advisory summary, symptoms to verify, safe triage steps, cultural controls, organic/biological recommendations, severity-gated chemical active ingredients, and prevention/safety guidance.

## Development

Requires Node.js and npm.

```sh
npm install
npm run dev
```

## Verification

```sh
npm test
npm run lint
npm run build
```
