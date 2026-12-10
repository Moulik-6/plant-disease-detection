$Root = $PSScriptRoot
$FrontendDir = Join-Path $Root "frontend"

Write-Host "Starting AgriScan (Stage 3 b_v2 Ensemble + React UI)..." -ForegroundColor Green

# 1. Launch FastAPI Backend in a new window
$BackendCmd = @"
Set-Location '$Root'
`$env:APP_CORS_ORIGINS = 'http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173'
`$env:APP_CHECKPOINTS = 'runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth'
`$env:APP_WEIGHTS = '0.23103831256354718,0.3035288108202008,0.46543287661625204'
`$env:APP_CALIBRATION = 'results/stage3/b_v2_ensemble.json'
`$env:APP_DEVICE = 'cpu'
Write-Host 'AgriScan FastAPI Backend (http://127.0.0.1:8000)' -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"@

Start-Process powershell -ArgumentList "-NoExit", "-Command", $BackendCmd

# 2. Launch React/Vite Frontend in a new window
$FrontendCmd = @"
Set-Location '$FrontendDir'
Write-Host 'AgriScan React Frontend (http://localhost:8080)' -ForegroundColor Cyan
npm.cmd run dev
"@

Start-Process powershell -ArgumentList "-NoExit", "-Command", $FrontendCmd

# 3. Wait briefly and open the browser
Write-Host "Waiting for servers to initialize..." -ForegroundColor Yellow
Start-Sleep -Seconds 5
Start-Process "http://localhost:8080"
