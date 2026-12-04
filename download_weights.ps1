$ZipFile = "agriscan_stage3_b_v2_weights.zip"
$Url = "https://github.com/Moulik-6/plant-disease-detection/releases/download/v1.0-weights/agriscan_stage3_b_v2_weights.zip"

Write-Host "Downloading AgriScan Stage 3 b_v2 weights..." -ForegroundColor Cyan
curl.exe -L --fail --progress-bar -o $ZipFile $Url

if ($LASTEXITCODE -ne 0) {
    Write-Error "Download failed. Check that the v1.0-weights release exists and is public."
    exit 1
}

Write-Host "Extracting weights into runs/..." -ForegroundColor Cyan
tar -xf $ZipFile
Remove-Item $ZipFile -Force

Write-Host "Done! Run .\start_agriscan.ps1 to launch AgriScan." -ForegroundColor Green
