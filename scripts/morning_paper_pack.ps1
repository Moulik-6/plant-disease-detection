[CmdletBinding()]
param(
    [string]$Bucket = "s3://plantdoc-checkpoints-results-2026",
    [string]$LogFile = "logs/morning_paper_pack.log",
    [switch]$SkipS3Sync
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

$StatusFile = "results/paper_pack/RUN_STATUS.txt"
$PythonExe = ".venv\Scripts\python.exe"
$StartTime = Get-Date
$Step1Status = if ($SkipS3Sync) { "SKIPPED" } else { "PENDING" }
$Step2Status = "PENDING"
$Step3Status = "PENDING"
$OverallStatus = "FAIL"
$FailureMessage = ""

function Write-Log {
    param([string]$Message)
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$ts] $Message"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding utf8
}

function Invoke-LoggedCommand {
    param(
        [string]$Label,
        [scriptblock]$CommandBlock
    )
    Write-Log ">>> $Label"
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $CommandBlock 2>&1 | ForEach-Object {
        $txt = $_.ToString()
        Write-Host $txt
        Add-Content -Path $LogFile -Value $txt -Encoding utf8
    }
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    if ($exitCode -ne 0) {
        throw "$Label failed with exit code $exitCode"
    }
}

try {
    $LogDir = Split-Path -Parent $LogFile
    if ($LogDir -and -not (Test-Path $LogDir)) {
        New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
    }
    $PaperDir = Split-Path -Parent $StatusFile
    if ($PaperDir -and -not (Test-Path $PaperDir)) {
        New-Item -ItemType Directory -Path $PaperDir -Force | Out-Null
    }
    Set-Content -Path $LogFile -Value "" -Encoding utf8

    Write-Log "========================================================================"
    Write-Log "AgriScan Morning Paper Pack & Deployment Prep"
    Write-Log "RepoRoot: $RepoRoot"
    Write-Log "Bucket:   $Bucket"
    Write-Log "LogFile:  $LogFile"
    Write-Log "========================================================================"

    if (-not (Test-Path $PythonExe)) {
        throw "Virtualenv Python executable not found at $PythonExe"
    }

    # ------------------------------------------------------------------------
    # Step 1: Sync stage3 results, overnight logs, and latest b_v2_* runs
    # ------------------------------------------------------------------------
    if (-not $SkipS3Sync) {
        if (-not (Get-Command "aws" -ErrorAction SilentlyContinue)) {
            throw "AWS CLI ('aws') not found on PATH."
        }

        $BucketClean = $Bucket.TrimEnd("/")
        if (-not (Test-Path "results/stage3")) {
            New-Item -ItemType Directory -Path "results/stage3" -Force | Out-Null
        }
        if (-not (Test-Path "logs/v2_overnight")) {
            New-Item -ItemType Directory -Path "logs/v2_overnight" -Force | Out-Null
        }

        Invoke-LoggedCommand "Sync results/stage3/ from S3" {
            aws s3 sync "$BucketClean/results/stage3/" "results/stage3/"
        }
        Invoke-LoggedCommand "Sync logs/v2_overnight/ from S3" {
            aws s3 sync "$BucketClean/logs/v2_overnight/" "logs/v2_overnight/"
        }

        Write-Log "Discovering latest runs/b_v2_* directories in $BucketClean/runs/..."
        $runListRaw = & aws s3 ls "$BucketClean/runs/" 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to list $BucketClean/runs/: $runListRaw"
        }

        $v2RunNames = @()
        foreach ($row in $runListRaw) {
            if ($row -match "PRE\s+(b_v2_[^/\s]+)/") {
                $v2RunNames += $Matches[1]
            }
        }

        if ($v2RunNames.Count -eq 0) {
            Write-Log "WARNING: No runs/b_v2_* prefixes found in $BucketClean/runs/."
        }

        foreach ($runName in $v2RunNames) {
            $subListRaw = & aws s3 ls "$BucketClean/runs/$runName/" 2>&1
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to list $BucketClean/runs/$runName/: $subListRaw"
            }

            $tsSubs = @()
            foreach ($sRow in $subListRaw) {
                if ($sRow -match "PRE\s+([^/\s]+)/") {
                    $cand = $Matches[1]
                    if ($cand -ne "eval") {
                        $tsSubs += $cand
                    }
                }
            }

            if ($tsSubs.Count -gt 0) {
                $latestSub = $tsSubs | Sort-Object -Descending | Select-Object -First 1
                $s3Src = "$BucketClean/runs/$runName/$latestSub/"
                $localDst = "runs/$runName/$latestSub/"
            }
            else {
                $s3Src = "$BucketClean/runs/$runName/"
                $localDst = "runs/$runName/"
            }

            if (-not (Test-Path $localDst)) {
                New-Item -ItemType Directory -Path $localDst -Force | Out-Null
            }

            Invoke-LoggedCommand "Sync selective artifacts (best.pth, config.yaml, eval/) from $s3Src" {
                aws s3 sync $s3Src $localDst --exclude "*" --include "best.pth" --include "config.yaml" --include "eval/*"
            }
        }

        $Step1Status = "PASS"
    }

    # ------------------------------------------------------------------------
    # Step 2: Build paper pack, CPU latency table, figures & v2 config check
    # ------------------------------------------------------------------------
    Invoke-LoggedCommand "Build paper pack + update v2 config + CPU smoke check" {
        & $PythonExe -u "scripts/build_paper_pack.py" --update-config
    }
    $Step2Status = "PASS"

    # ------------------------------------------------------------------------
    # Step 3: Full pytest suite
    # ------------------------------------------------------------------------
    Invoke-LoggedCommand "Run full pytest suite" {
        & $PythonExe -u -m pytest tests/ -v
    }
    $Step3Status = "PASS"
    $OverallStatus = "PASS"
}
catch {
    $FailureMessage = $_.Exception.Message
    if ($Step1Status -eq "PENDING") { $Step1Status = "FAIL" }
    elseif ($Step2Status -eq "PENDING") { $Step2Status = "FAIL" }
    elseif ($Step3Status -eq "PENDING") { $Step3Status = "FAIL" }
    $OverallStatus = "FAIL"
    Write-Log "ERROR: $FailureMessage"
}
finally {
    $EndTime = Get-Date
    $Duration = [math]::Round(($EndTime - $StartTime).TotalSeconds, 2)
    $StatusBody = @(
        "STATUS: $OverallStatus"
        "STARTED: $($StartTime.ToString('o'))"
        "FINISHED: $($EndTime.ToString('o'))"
        "DURATION_SECONDS: $Duration"
        "BUCKET: $Bucket"
        "STEP_1_S3_SYNC: $Step1Status"
        "STEP_2_BUILD_PAPER_PACK: $Step2Status"
        "STEP_3_PYTEST: $Step3Status"
        "LOG_FILE: $LogFile"
    )
    if ($FailureMessage) {
        $StatusBody += "ERROR: $FailureMessage"
    }
    Set-Content -Path $StatusFile -Value ($StatusBody -join "`n") -Encoding utf8
    Write-Log "Wrote run status ($OverallStatus) to $StatusFile"
    Pop-Location
}

if ($OverallStatus -ne "PASS") {
    exit 1
}
exit 0
