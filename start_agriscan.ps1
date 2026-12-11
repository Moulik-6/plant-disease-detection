$Root = $PSScriptRoot
$FrontendDir = Join-Path $Root "frontend"

Write-Host "Starting AgriScan (Stage 3 b_v2 Ensemble + React UI)..." -ForegroundColor Green

$OnnxDir = Join-Path $Root "runs\onnx"
$RequiredOnnxFiles = @(
    (Join-Path $OnnxDir "resnet50.onnx"),
    (Join-Path $OnnxDir "efficientnet_v2_s.onnx"),
    (Join-Path $OnnxDir "vit_b_16.onnx")
)
$MissingOnnxFiles = @($RequiredOnnxFiles | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })

if ($MissingOnnxFiles.Count -gt 0) {
    $ResolvedBackend = 'pytorch'
    $BackendMsg = 'FP32 ONNX model(s) missing in runs/onnx; falling back to PyTorch backend.'
    $BackendColor = 'Yellow'
} elseif (-not [string]::IsNullOrWhiteSpace($env:APP_BACKEND)) {
    $ResolvedBackend = $env:APP_BACKEND.Trim()
    $BackendMsg = "Using configured APP_BACKEND='$ResolvedBackend'."
    $BackendColor = 'Cyan'
} else {
    $ResolvedBackend = 'onnx'
    $BackendMsg = 'FP32 ONNX models found in runs/onnx (resnet50, efficientnet_v2_s, vit_b_16); ONNX backend active.'
    $BackendColor = 'Green'
}

Write-Host $BackendMsg -ForegroundColor $BackendColor
$OnnxEnvLine = if ($ResolvedBackend.ToLowerInvariant() -eq 'onnx') { "`$env:APP_ONNX_DIR = 'runs/onnx'" } else { "" }

# 1. Launch FastAPI Backend in a new window
$BackendCmd = @"
Set-Location '$Root'
`$env:APP_CORS_ORIGINS = 'http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173'
`$env:APP_CHECKPOINTS = 'runs/b_v2_resnet50/20261201_135846/best.pth,runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth,runs/b_v2_vit_b_16/20261201_142739/best.pth'
`$env:APP_WEIGHTS = '0.23103831256354718,0.3035288108202008,0.46543287661625204'
`$env:APP_CALIBRATION = 'results/stage3/b_v2_ensemble.json'
`$env:APP_DEVICE = 'cpu'
`$env:APP_BACKEND = '$ResolvedBackend'
$OnnxEnvLine
Write-Host 'AgriScan FastAPI Backend (http://127.0.0.1:8000)' -ForegroundColor Cyan
Write-Host '$BackendMsg' -ForegroundColor $BackendColor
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
