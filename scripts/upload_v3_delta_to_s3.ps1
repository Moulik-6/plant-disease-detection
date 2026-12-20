<#
.SYNOPSIS
  Uploads ONLY clean Stage B1 v3 delta data, configs, and scripts to S3.
  Strictly excludes:
    - Rice pre-augmented files (aug_*)
    - Cotton Augmented Dataset.zip & sar_cld_2024.zip
    - Mango .HEIC originals, Augmented_Mango_Leaf_Diseases_Dataset, and Splitted_ Mango_Leaf_Diseases_Dataset
    - Does NOT touch data/manifest_v2.csv or existing runs/ checkpoints
#>
param(
    [string]$Bucket = "s3://plantdoc-checkpoints-results-2026",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$Bucket = $Bucket.TrimEnd("/")
$Delta = "$Bucket/data/v3_delta"
$Extra = @()
if ($DryRun) { $Extra += "--dryrun" }

Write-Host "=== Uploading clean v3 delta -> $Delta ===" -ForegroundColor Cyan

function Sync-Delta {
    param([string]$LocalPath, [string]$S3Path, [string[]]$Filters = @())
    if (-not (Test-Path $LocalPath)) {
        throw "Required local path missing: $LocalPath"
    }
    Write-Host "[SYNC] $LocalPath -> $S3Path" -ForegroundColor Yellow
    $cmdArgs = @("s3", "sync", $LocalPath, $S3Path, "--only-show-errors") + $Filters + $Extra
    & aws @cmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "aws s3 sync failed for $LocalPath (exit $LASTEXITCODE)"
    }
}

# 1. PlantWild v2
Sync-Delta "data/plantwild_v2/plantwild_v2" "$Delta/plantwild_v2/plantwild_v2"

# 2. Rice (clean originals ONLY — exclude all aug_* filenames)
Sync-Delta "data/external/rice/Rice_Leaf_AUG" "$Delta/external/rice/Rice_Leaf_AUG" @(
    "--exclude", "*aug_*",
    "--exclude", "*AUG_*",
    "--exclude", "*augment*"
)

# 3. Wheat (clean non_dup_dataset)
Sync-Delta "data/external/wheat/non_dup_dataset" "$Delta/external/wheat/non_dup_dataset"

# 4. Cotton (Original Dataset ONLY — never upload Augmented Dataset.zip or sar_cld_2024.zip)
Sync-Delta "data/external/cotton/original/Original Dataset" "$Delta/external/cotton/original/Original Dataset"

# 5. Mango (converted clean JPGs ONLY — excludes .HEIC, Augmented, and Splitted)
Sync-Delta "data/external/mango/original_jpg" "$Delta/external/mango/original_jpg" @(
    "--exclude", "*.HEIC",
    "--exclude", "*.heic"
)

# 6. Sugarcane (clean)
Sync-Delta "data/external/sugarcane" "$Delta/external/sugarcane"

# 7. v3 Configs & Scripts
Write-Host "[CP] Uploading v3 configs and scripts -> $Bucket/" -ForegroundColor Yellow
$Files = @(
    "ml/configs/labels/unified_classes_v3.yaml",
    "ml/configs/mappings/external_crops_v3_map.yaml",
    "ml/configs/experiment/v3_effnetv2s_384.yaml",
    "ml/configs/experiment/v3_dinov2_vitb14_392.yaml",
    "ml/configs/experiment/v3_bioclip2_vitl14.yaml",
    "scripts/build_manifest_v3.py",
    "scripts/ec2_build_and_verify_v3.sh"
)
foreach ($f in $Files) {
    if (-not (Test-Path $f)) { throw "Missing file: $f" }
    $dest = "$Bucket/$($f -replace '\\','/')"
    & aws s3 cp $f $dest @Extra
    if ($LASTEXITCODE -ne 0) { throw "aws s3 cp failed for $f" }
}

Write-Host "=== Upload complete! Ready to run scripts/ec2_build_and_verify_v3.sh on EC2. ===" -ForegroundColor Green
