#!/usr/bin/env bash
# ==============================================================================
# scripts/run_v2_overnight_extra.sh
#
# Unattended AWS runner for Regime B v2 ablations, lightweight EfficientNet-B0
# baseline, 2x TTA 3-model ensemble evaluation, and error analysis + Grad-CAM.
#
# Usage:
#   chmod +x scripts/run_v2_overnight_extra.sh
#   AUTO_SHUTDOWN=1 ./scripts/run_v2_overnight_extra.sh
#
# Optional Environment Overrides:
#   S3_BUCKET      Target S3 bucket (default: s3://plantdoc-checkpoints-results-2026)
#   AUTO_SHUTDOWN  Set to 1 to run `sudo shutdown -h now` on EXIT (default: 0)
#   NTFY_TOPIC     Optional ntfy.sh topic for phone push alerts (default: disabled)
#   MANIFEST       Manifest CSV path (default: data/manifest_v2.csv)
#   LOG_DIR        Local log directory (default: logs/v2_overnight_extra)
#   PYTHON_BIN     Python executable (default: python, or python3)
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

S3_BUCKET="${S3_BUCKET:-s3://plantdoc-checkpoints-results-2026}"
S3_BUCKET="${S3_BUCKET%/}"
if [[ "$S3_BUCKET" != s3://* ]]; then
    S3_BUCKET="s3://${S3_BUCKET}"
fi

AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"
NTFY_TOPIC="${NTFY_TOPIC:-}"
MANIFEST="${MANIFEST:-data/manifest_v2.csv}"
LOG_DIR="${LOG_DIR:-logs/v2_overnight_extra}"
EVAL_SETS="pv_clean_test,field_val,field_test,other_pool"
CURRENT_STEP="init"

if [ -z "${PYTHON_BIN:-}" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    else
        PYTHON_BIN="python3"
    fi
fi

mkdir -p "$LOG_DIR" "results/stage3"

declare -a TTA_BAK_DIRS=()

restore_notta_evals() {
    local rdir
    if [ ${#TTA_BAK_DIRS[@]} -gt 0 ]; then
        for rdir in "${TTA_BAK_DIRS[@]}"; do
            if [ -d "${rdir}/eval.__notta_bak" ]; then
                rm -rf "${rdir}/eval"
                mv "${rdir}/eval.__notta_bak" "${rdir}/eval"
            fi
        done
        TTA_BAK_DIRS=()
    fi
}

sync_logs() {
    echo "[*] Syncing ${LOG_DIR}/ -> ${S3_BUCKET}/logs/v2_overnight_extra/"
    aws s3 sync "${LOG_DIR}/" "${S3_BUCKET}/logs/v2_overnight_extra/"
}

sync_stage3() {
    echo "[*] Syncing results/stage3/ -> ${S3_BUCKET}/results/stage3/"
    aws s3 sync "results/stage3/" "${S3_BUCKET}/results/stage3/"
}

sync_run_dir() {
    local run_dir="$1"
    echo "[*] Syncing ${run_dir}/ -> ${S3_BUCKET}/${run_dir}/ (excluding *last.pth)"
    aws s3 sync "${run_dir}/" "${S3_BUCKET}/${run_dir}/" --exclude "*last.pth"
}

notify_phone() {
    local title="$1"
    local message="$2"
    local priority="${3:-default}"
    if [ -z "${NTFY_TOPIC:-}" ]; then
        return 0
    fi
    curl -fsS --max-time 10 \
        -H "Title: $title" \
        -H "Priority: $priority" \
        -d "$message" \
        "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 || true
}

cleanup() {
    local exit_status=$?
    set +e
    restore_notta_evals
    echo "================================================================================"
    echo "[*] Overnight extra pipeline exiting (status: ${exit_status}) at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    local logs_sync_status="ok"
    local stage3_sync_status="ok"
    aws s3 sync "${LOG_DIR}/" "${S3_BUCKET}/logs/v2_overnight_extra/" || logs_sync_status="failed"
    aws s3 sync "results/stage3/" "${S3_BUCKET}/results/stage3/" || stage3_sync_status="failed"
    local s3_status="logs=${logs_sync_status}, stage3=${stage3_sync_status}"
    if [ "$exit_status" -eq 0 ]; then
        notify_phone \
            "AgriScan v2 Extra Complete" \
            "Finished cleanly (exit=${exit_status}). S3 sync: ${s3_status}. Auto-shutdown=${AUTO_SHUTDOWN:-0}." \
            "default"
    else
        notify_phone \
            "AgriScan v2 Extra Failed" \
            "Exited with code ${exit_status} during '${CURRENT_STEP}'. S3 sync: ${s3_status}. Auto-shutdown=${AUTO_SHUTDOWN:-0}." \
            "urgent"
    fi
    if [ "${AUTO_SHUTDOWN:-0}" = "1" ]; then
        echo "[*] AUTO_SHUTDOWN=1 set. Initiating poweroff..."
        sudo shutdown -h now || true
    else
        echo "[*] AUTO_SHUTDOWN disabled (AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-0})."
    fi
    echo "================================================================================"
}
trap cleanup EXIT

resolve_latest_local_run() {
    local group="$1"
    local base_dir="runs/${group}"
    local cand
    if [ ! -d "$base_dir" ]; then
        return 1
    fi
    while IFS= read -r cand; do
        cand="${cand%/}"
        if [ -f "${cand}/best.pth" ]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done < <(find "$base_dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -r)
    return 1
}

ensure_v2_run() {
    local group="$1"
    local resolved=""
    if resolved="$(resolve_latest_local_run "$group")"; then
        echo "[*] Found local run for ${group}: ${resolved}" >&2
        printf '%s\n' "$resolved"
        return 0
    fi

    echo "[*] Missing local best.pth for ${group}; checking ${S3_BUCKET}/runs/${group}/..." >&2
    local latest_ts=""
    latest_ts="$(
        aws s3 ls "${S3_BUCKET}/runs/${group}/" 2>/dev/null \
            | awk '/PRE / {sub(/\/$/, "", $2); if ($2 != "eval") print $2}' \
            | sort -r \
            | head -n 1 || true
    )"

    if [ -n "$latest_ts" ]; then
        mkdir -p "runs/${group}/${latest_ts}"
        aws s3 sync "${S3_BUCKET}/runs/${group}/${latest_ts}/" "runs/${group}/${latest_ts}/" --exclude "*last.pth" >&2
    else
        mkdir -p "runs/${group}"
        aws s3 sync "${S3_BUCKET}/runs/${group}/" "runs/${group}/" --exclude "*last.pth" >&2
    fi

    if resolved="$(resolve_latest_local_run "$group")"; then
        echo "[*] Pulled S3 run for ${group}: ${resolved}" >&2
        printf '%s\n' "$resolved"
        return 0
    fi

    echo "ERROR: Could not resolve runs/${group}/* with best.pth locally or from ${S3_BUCKET}." >&2
    return 1
}

run_step_logged() {
    local log_file="$1"
    shift
    echo "[*] Logging to ${log_file}"
    local rc=0
    "$@" 2>&1 | tee -a "$log_file" || rc=$?
    if [ "$rc" -ne 0 ]; then
        notify_phone \
            "AgriScan Step Failed" \
            "${CURRENT_STEP} failed (exit=${rc}). Log: ${log_file}." \
            "high"
        return "$rc"
    fi
}

echo "================================================================================"
echo "AgriScan Regime B v2 Overnight Extra Pipeline"
echo "Repo Root:     ${REPO_ROOT}"
echo "Python:        ${PYTHON_BIN}"
echo "Manifest:      ${MANIFEST}"
echo "Eval Sets:     ${EVAL_SETS}"
echo "S3 Bucket:     ${S3_BUCKET}"
echo "Log Dir:       ${LOG_DIR}"
echo "Auto Shutdown: ${AUTO_SHUTDOWN}"
echo "ntfy Alerts:   $([ -n "${NTFY_TOPIC:-}" ] && echo "enabled" || echo "disabled")"
echo "Started (UTC): $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "================================================================================"

notify_phone \
    "AgriScan v2 Extra Started" \
    "Overnight pipeline started (AUTO_SHUTDOWN=${AUTO_SHUTDOWN}, S3=${S3_BUCKET})." \
    "low"

# Resolve baseline v2 ensemble member runs (pull from S3 only if missing locally)
CURRENT_STEP="resolve baseline v2 runs"
RESNET_RUN="$(ensure_v2_run "b_v2_resnet50")"
EFFNET_RUN="$(ensure_v2_run "b_v2_efficientnet_v2_s")"
VIT_RUN="$(ensure_v2_run "b_v2_vit_b_16")"

echo "Resolved v2 Runs:"
echo "  - ResNet-50:        ${RESNET_RUN}"
echo "  - EfficientNetV2-S: ${EFFNET_RUN}"
echo "  - ViT-B/16:         ${VIT_RUN}"

# ------------------------------------------------------------------------------
# Step 1: Ablation - No Phone-Camera Augmentations
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 1/5: Ablation - No Phone-Camera Augmentations"
STEP1_LOG="${LOG_DIR}/step1_ablation_no_phone.log"
: > "$STEP1_LOG"
echo "[*] [Step 1/5] Training & evaluating b_v2_ablation_no_phone.yaml..." | tee -a "$STEP1_LOG"
run_step_logged "$STEP1_LOG" "$PYTHON_BIN" -u ml/train.py --exp ml/configs/experiment/b_v2_ablation_no_phone.yaml
RUN_NO_PHONE="$(resolve_latest_local_run "b_v2_ablation_no_phone_efficientnet_v2_s")"
run_step_logged "$STEP1_LOG" "$PYTHON_BIN" -u ml/evaluate.py \
    --run "$RUN_NO_PHONE" \
    --sets "$EVAL_SETS" \
    --manifest "$MANIFEST"
sync_run_dir "$RUN_NO_PHONE" | tee -a "$STEP1_LOG"
sync_logs
notify_phone "AgriScan Step 1/5 Done" "No-phone ablation finished and synced (${RUN_NO_PHONE})." "default"

# ------------------------------------------------------------------------------
# Step 2: Ablation - No EMA & No CutMix
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 2/5: Ablation - No EMA & No CutMix"
STEP2_LOG="${LOG_DIR}/step2_ablation_no_ema_cutmix.log"
: > "$STEP2_LOG"
echo "[*] [Step 2/5] Training & evaluating b_v2_ablation_no_ema_cutmix.yaml..." | tee -a "$STEP2_LOG"
run_step_logged "$STEP2_LOG" "$PYTHON_BIN" -u ml/train.py --exp ml/configs/experiment/b_v2_ablation_no_ema_cutmix.yaml
RUN_NO_EMA_CUTMIX="$(resolve_latest_local_run "b_v2_ablation_no_ema_cutmix_efficientnet_v2_s")"
run_step_logged "$STEP2_LOG" "$PYTHON_BIN" -u ml/evaluate.py \
    --run "$RUN_NO_EMA_CUTMIX" \
    --sets "$EVAL_SETS" \
    --manifest "$MANIFEST"
sync_run_dir "$RUN_NO_EMA_CUTMIX" | tee -a "$STEP2_LOG"
sync_logs
notify_phone "AgriScan Step 2/5 Done" "No-EMA/CutMix ablation finished and synced (${RUN_NO_EMA_CUTMIX})." "default"

# ------------------------------------------------------------------------------
# Step 3: Lightweight Mobile-Ready Baseline (EfficientNet-B0) + Calibration
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 3/5: EfficientNet-B0 + Calibration"
STEP3_LOG="${LOG_DIR}/step3_efficientnet_b0.log"
: > "$STEP3_LOG"
echo "[*] [Step 3/5] Training, evaluating & calibrating b_v2_efficientnet_b0.yaml..." | tee -a "$STEP3_LOG"
run_step_logged "$STEP3_LOG" "$PYTHON_BIN" -u ml/train.py --exp ml/configs/experiment/b_v2_efficientnet_b0.yaml
RUN_EFFNET_B0="$(resolve_latest_local_run "b_v2_light_efficientnet_b0")"
run_step_logged "$STEP3_LOG" "$PYTHON_BIN" -u ml/evaluate.py \
    --run "$RUN_EFFNET_B0" \
    --sets "$EVAL_SETS" \
    --manifest "$MANIFEST"
run_step_logged "$STEP3_LOG" "$PYTHON_BIN" -u ml/analysis/calibrate.py \
    --eval-dir "${RUN_EFFNET_B0}/eval" \
    --name "b_v2_light" \
    --out-dir "results/stage3"
sync_run_dir "$RUN_EFFNET_B0" | tee -a "$STEP3_LOG"
sync_stage3 | tee -a "$STEP3_LOG"
sync_logs
notify_phone "AgriScan Step 3/5 Done" "EfficientNet-B0 training, eval, and calibration synced." "default"

# ------------------------------------------------------------------------------
# Step 4: 2x Horizontal-Flip TTA 3-Model Ensemble Evaluation
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 4/5: 2x TTA 3-Model Ensemble Evaluation"
STEP4_LOG="${LOG_DIR}/step4_ensemble_tta.log"
: > "$STEP4_LOG"
echo "[*] [Step 4/5] Evaluating 3-model v2 ensemble with --tta..." | tee -a "$STEP4_LOG"

# Preserve existing non-TTA eval/ directories on the 3 base v2 runs
for rdir in "$RESNET_RUN" "$EFFNET_RUN" "$VIT_RUN"; do
    if [ -d "${rdir}/eval" ] && [ ! -d "${rdir}/eval.__notta_bak" ]; then
        mv "${rdir}/eval" "${rdir}/eval.__notta_bak"
        TTA_BAK_DIRS+=("$rdir")
    fi
done

run_step_logged "$STEP4_LOG" "$PYTHON_BIN" -u ml/evaluate.py \
    --run "$RESNET_RUN" \
    --run "$EFFNET_RUN" \
    --run "$VIT_RUN" \
    --ensemble \
    --tta \
    --sets "$EVAL_SETS" \
    --manifest "$MANIFEST" \
    --out "results/stage3/b_v2_ensemble_tta"

restore_notta_evals
sync_stage3 | tee -a "$STEP4_LOG"
sync_logs
notify_phone "AgriScan Step 4/5 Done" "2x TTA 3-model ensemble evaluation synced." "default"

# ------------------------------------------------------------------------------
# Step 5: Error Analysis (v2 Ensemble) & Grad-CAM Panels (v2 EfficientNetV2-S)
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 5/5: Error Analysis & Grad-CAM"
STEP5_LOG="${LOG_DIR}/step5_error_analysis.log"
: > "$STEP5_LOG"
echo "[*] [Step 5/5] Running error analysis & Grad-CAM diagnostics..." | tee -a "$STEP5_LOG"

if [ ! -f "results/stage3/b_v2_ensemble/predictions_field_test.csv" ] && [ ! -f "results/stage3/b_v2_ensemble/eval/predictions_field_test.csv" ]; then
    echo "[*] Syncing results/stage3/b_v2_ensemble/ from S3..." | tee -a "$STEP5_LOG"
    aws s3 sync "${S3_BUCKET}/results/stage3/b_v2_ensemble/" "results/stage3/b_v2_ensemble/" 2>&1 | tee -a "$STEP5_LOG"
fi

run_step_logged "$STEP5_LOG" "$PYTHON_BIN" -u ml/analysis/error_analysis.py \
    --eval-dir "results/stage3/b_v2_ensemble" \
    --set "field_test" \
    --manifest "$MANIFEST" \
    --out "results/stage3/error_analysis_ensemble"

run_step_logged "$STEP5_LOG" "$PYTHON_BIN" -u ml/analysis/error_analysis.py \
    --eval-dir "${EFFNET_RUN}/eval" \
    --set "field_test" \
    --manifest "$MANIFEST" \
    --gradcam \
    --run "$EFFNET_RUN" \
    --out "results/stage3/error_analysis_effnet_gradcam"

sync_stage3 | tee -a "$STEP5_LOG"
sync_logs
CURRENT_STEP="completed"
notify_phone "AgriScan Step 5/5 Done" "Error analysis and Grad-CAM panels synced." "default"

echo "[*] All 5 overnight extra steps completed successfully."
