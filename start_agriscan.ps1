$Root = $PSScriptRoot
$FrontendDir = Join-Path $Root "frontend"

Write-Host "Starting AgriScan v3 (102-Class 3-Family ONNX Ensemble + React UI)..." -ForegroundColor Green

$OnnxDir = Join-Path $Root "runs\onnx_3fam_v3"
$RequiredOnnxFiles = @(
    (Join-Path $OnnxDir "effnetv2_s_fp32.onnx"),
    (Join-Path $OnnxDir "dinov2_vitb14_int8.onnx"),
    (Join-Path $OnnxDir "bioclip2_vitl14_int8.onnx"),
    (Join-Path $OnnxDir "class_map.json")
)
$MissingOnnxFiles = @($RequiredOnnxFiles | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })

if ($MissingOnnxFiles.Count -gt 0) {
    Write-Host "Missing v3 ONNX bundle file(s) in runs/onnx_3fam_v3:" -ForegroundColor Red
    $MissingOnnxFiles | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}

$ResolvedBackend = if (-not [string]::IsNullOrWhiteSpace($env:APP_BACKEND)) { $env:APP_BACKEND.Trim() } else { 'onnx' }
$BackendMsg = "v3 ONNX bundle found in runs/onnx_3fam_v3 (effnetv2_s_fp32 + dinov2_vitb14_int8 + bioclip2_vitl14_int8); backend='$ResolvedBackend'."
Write-Host $BackendMsg -ForegroundColor Green

# 1. Launch FastAPI Backend in a new window
$BackendCmd = @"
Set-Location '$Root'
`$env:APP_CORS_ORIGINS = 'http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173'
`$env:APP_DEVICE = 'cpu'
`$env:APP_BACKEND = '$ResolvedBackend'
`$env:APP_ORT_ALLOW_SPINNING = '0'
Write-Host 'AgriScan v3 FastAPI Backend (http://127.0.0.1:8000)' -ForegroundColor Cyan
Write-Host '$BackendMsg' -ForegroundColor Green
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
