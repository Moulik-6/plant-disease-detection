#!/usr/bin/env bash
# ==============================================================================
# scripts/run_v2_overnight_extra.sh
#
# Spot-hardened unattended AWS runner for Regime B v2 ablations, lightweight
# EfficientNet-B0 baseline, 2x TTA 3-model ensemble evaluation, and error analysis.
#
# Usage:
#   chmod +x scripts/run_v2_overnight_extra.sh
#   AUTO_TERMINATE=1 ./scripts/run_v2_overnight_extra.sh
#
# Optional Environment Overrides:
#   S3_BUCKET               Target S3 bucket (default: s3://plantdoc-checkpoints-results-2026)
#   AUTO_SHUTDOWN           Set to 1 to run `sudo shutdown -h now` on EXIT (default: 0)
#   SHUTDOWN                Alias for AUTO_SHUTDOWN (default: 0)
#   AUTO_TERMINATE          Set to 1 to call ec2 terminate-instances on EXIT (default: 0)
#   PER_RUN_TIMEOUT         Per-step timeout (default: 4h)
#   SPOT_SYNC_INTERVAL_SEC  Periodic S3 sync interval including last.pth (default: 300)
#   SPOT_POLL_INTERVAL_SEC  EC2 Spot IMDSv2 interruption poll interval (default: 15)
#   KEEP_LAST_ON_DONE       Keep last.pth in S3 after step completes (default: 0)
#   NTFY_TOPIC              Optional ntfy.sh topic for phone push alerts
#   MANIFEST                Manifest CSV path (default: data/manifest_v2.csv)
#   LOG_DIR                 Local log directory (default: logs/v2_overnight_extra)
#   PYTHON_BIN              Python executable override
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

# shellcheck source=scripts/spot_helpers.sh
source "${SCRIPT_DIR}/spot_helpers.sh"

S3_BUCKET="$(spot_normalize_s3_bucket "${S3_BUCKET:-s3://plantdoc-checkpoints-results-2026}")"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-${SHUTDOWN:-0}}"
AUTO_TERMINATE="${AUTO_TERMINATE:-0}"
PER_RUN_TIMEOUT="${PER_RUN_TIMEOUT:-4h}"
MANIFEST="${MANIFEST:-data/manifest_v2.csv}"
LOG_DIR="${LOG_DIR:-logs/v2_overnight_extra}"
EVAL_SETS="pv_clean_test,field_val,field_test,other_pool"
CURRENT_STEP="init"
ACTIVE_SYNC_DIR=""
PYTHON_BIN="$(spot_detect_python)"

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
    echo "[*] Syncing ${LOG_DIR}/ -> ${S3_BUCKET}/${LOG_DIR}/"
    aws s3 sync "${LOG_DIR}/" "${S3_BUCKET}/${LOG_DIR}/" --exclude "*.tmp"
}

sync_stage3() {
    echo "[*] Syncing results/stage3/ -> ${S3_BUCKET}/results/stage3/"
    aws s3 sync "results/stage3/" "${S3_BUCKET}/results/stage3/" --exclude "*.tmp"
}

handle_signal() {
    local sig="$1"
    echo "[!] Received signal ${sig} during '${CURRENT_STEP}'. Stopping active child and flushing last.pth..." >&2
    SPOT_INTERRUPTED=1
    if [ -n "${SPOT_ACTIVE_CHILD_PID:-}" ] && kill -0 "$SPOT_ACTIVE_CHILD_PID" 2>/dev/null; then
        kill -TERM "$SPOT_ACTIVE_CHILD_PID" 2>/dev/null || true
        sleep 3 || true
        kill -KILL "$SPOT_ACTIVE_CHILD_PID" 2>/dev/null || true
    fi
    exit 143
}

cleanup() {
    local exit_status=$?
    set +e
    restore_notta_evals
    echo "================================================================================"
    echo "[*] Overnight extra pipeline exiting (status: ${exit_status}) at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    local runs_sync_status="ok"
    local logs_sync_status="ok"
    local stage3_sync_status="ok"

    # On failure/interruption, always preserve last.pth in S3 for Spot resume
    if [ "$exit_status" -ne 0 ]; then
        if [ -n "${ACTIVE_SYNC_DIR:-}" ] && [ -d "${ACTIVE_SYNC_DIR}" ]; then
            spot_sync_active_path "$S3_BUCKET" "$ACTIVE_SYNC_DIR" || runs_sync_status="failed"
        elif [ -d "runs" ]; then
            spot_sync_active_path "$S3_BUCKET" "runs" || runs_sync_status="failed"
        fi
    fi

    aws s3 sync "${LOG_DIR}/" "${S3_BUCKET}/${LOG_DIR}/" --exclude "*.tmp" || logs_sync_status="failed"
    aws s3 sync "results/stage3/" "${S3_BUCKET}/results/stage3/" --exclude "*.tmp" || stage3_sync_status="failed"
    local s3_status="runs=${runs_sync_status}, logs=${logs_sync_status}, stage3=${stage3_sync_status}"

    if [ "$exit_status" -eq 0 ]; then
        spot_notify_phone \
            "AgriScan v2 Extra Complete" \
            "Finished cleanly (exit=${exit_status}). S3 sync: ${s3_status}. Auto-terminate=${AUTO_TERMINATE}, Auto-shutdown=${AUTO_SHUTDOWN}." \
            "default"
    else
        spot_notify_phone \
            "AgriScan v2 Extra Stopped" \
            "Exited (${exit_status}) during '${CURRENT_STEP}'. S3 sync: ${s3_status}. Active last.pth preserved." \
            "urgent"
    fi

    spot_auto_terminate "$AUTO_SHUTDOWN" "$AUTO_TERMINATE"
    echo "================================================================================"
}
trap 'handle_signal TERM' TERM
trap 'handle_signal INT' INT
trap cleanup EXIT

ensure_v2_run() {
    local group="$1"
    local resolved=""
    if resolved="$(spot_find_local_file_latest_dir "runs/${group}" "best.pth")"; then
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
        aws s3 sync "${S3_BUCKET}/runs/${group}/${latest_ts}/" "runs/${group}/${latest_ts}/" --exclude "*last.pth" --exclude "*.tmp" >&2
    else
        mkdir -p "runs/${group}"
        aws s3 sync "${S3_BUCKET}/runs/${group}/" "runs/${group}/" --exclude "*last.pth" --exclude "*.tmp" >&2
    fi

    if resolved="$(spot_find_local_file_latest_dir "runs/${group}" "best.pth")"; then
        echo "[*] Pulled S3 run for ${group}: ${resolved}" >&2
        printf '%s\n' "$resolved"
        return 0
    fi

    echo "ERROR: Could not resolve runs/${group}/* with best.pth locally or from ${S3_BUCKET}." >&2
    return 1
}

run_step_logged() {
    local log_file="$1"
    local sync_scope="$2"
    shift 2
    echo "[*] Logging to ${log_file}"
    local rc=0
    spot_run_with_sync "$S3_BUCKET" "$sync_scope" "$PER_RUN_TIMEOUT" "$log_file" "${S3_BUCKET}/${LOG_DIR}" "$@" || rc=$?
    if [ "$rc" -ne 0 ]; then
        spot_notify_phone \
            "AgriScan Step Failed" \
            "${CURRENT_STEP} exited (code=${rc}). Log: ${log_file}." \
            "high"
        return "$rc"
    fi
}

# Runs train + eval (+ optional calibrate) with Spot .done skip and last.pth auto-resume.
run_spot_train_and_eval() {
    local exp_yaml="$1"
    local run_group="$2"
    local log_file="$3"
    local calibrate_name="${4:-}"

    local group_dir="runs/${run_group}"
    local resume_dir=""
    local resolve_rc=0
    resume_dir="$(spot_resolve_or_pull_resume "$S3_BUCKET" "$group_dir")" || resolve_rc=$?
    if [ "$resolve_rc" -eq 2 ]; then
        echo "[*] [SKIP] ${run_group} already completed (.done found locally or on S3)." | tee -a "$log_file"
        return 0
    fi

    mkdir -p "$group_dir"
    ACTIVE_SYNC_DIR="$group_dir"

    if [ "$resolve_rc" -eq 0 ] && [ -n "$resume_dir" ]; then
        echo "[*] Resuming ${run_group} from ${resume_dir}/last.pth..." | tee -a "$log_file"
        run_step_logged "$log_file" "$group_dir" "$PYTHON_BIN" -u ml/train.py --resume "$resume_dir"
    else
        echo "[*] Starting fresh training for ${exp_yaml} (${run_group})..." | tee -a "$log_file"
        run_step_logged "$log_file" "$group_dir" "$PYTHON_BIN" -u ml/train.py --exp "$exp_yaml"
    fi

    local run_dir
    run_dir="$(spot_find_local_file_latest_dir "$group_dir" "best.pth")"
    run_step_logged "$log_file" "$group_dir" "$PYTHON_BIN" -u ml/evaluate.py \
        --run "$run_dir" \
        --sets "$EVAL_SETS" \
        --manifest "$MANIFEST"

    if [ -n "$calibrate_name" ]; then
        run_step_logged "$log_file" "$group_dir" "$PYTHON_BIN" -u ml/analysis/calibrate.py \
            --eval-dir "${run_dir}/eval" \
            --name "$calibrate_name" \
            --out-dir "results/stage3"
        sync_stage3 | tee -a "$log_file"
    fi

    touch "${run_dir}/.done" "${group_dir}/.done"
    spot_sync_completed_run "$S3_BUCKET" "$run_dir" | tee -a "$log_file"
    aws s3 cp "${group_dir}/.done" "${S3_BUCKET}/${group_dir}/.done" >/dev/null 2>&1 || true
    ACTIVE_SYNC_DIR=""
    sync_logs
}

echo "================================================================================"
echo "AgriScan Regime B v2 Overnight Extra Pipeline (Spot-Hardened)"
echo "Repo Root:      ${REPO_ROOT}"
echo "Python:         ${PYTHON_BIN}"
echo "Manifest:       ${MANIFEST}"
echo "Eval Sets:      ${EVAL_SETS}"
echo "S3 Bucket:      ${S3_BUCKET}"
echo "Log Dir:        ${LOG_DIR}"
echo "Spot Sync Sec:  ${SPOT_SYNC_INTERVAL_SEC:-300}"
echo "Auto Shutdown:  ${AUTO_SHUTDOWN} | Auto Terminate: ${AUTO_TERMINATE}"
echo "ntfy Alerts:    $([ -n "${NTFY_TOPIC:-}" ] && echo "enabled" || echo "disabled")"
echo "Started (UTC):  $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo "================================================================================"

spot_notify_phone \
    "AgriScan v2 Extra Started" \
    "Spot-hardened pipeline started (AUTO_TERMINATE=${AUTO_TERMINATE}, AUTO_SHUTDOWN=${AUTO_SHUTDOWN}, S3=${S3_BUCKET})." \
    "low"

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
echo "[*] [Step 1/5] b_v2_ablation_no_phone.yaml..." | tee -a "$STEP1_LOG"
run_spot_train_and_eval \
    "ml/configs/experiment/b_v2_ablation_no_phone.yaml" \
    "b_v2_ablation_no_phone_efficientnet_v2_s" \
    "$STEP1_LOG"
spot_notify_phone "AgriScan Step 1/5 Done" "No-phone ablation finished and synced." "default"

# ------------------------------------------------------------------------------
# Step 2: Ablation - No EMA & No CutMix
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 2/5: Ablation - No EMA & No CutMix"
STEP2_LOG="${LOG_DIR}/step2_ablation_no_ema_cutmix.log"
: > "$STEP2_LOG"
echo "[*] [Step 2/5] b_v2_ablation_no_ema_cutmix.yaml..." | tee -a "$STEP2_LOG"
run_spot_train_and_eval \
    "ml/configs/experiment/b_v2_ablation_no_ema_cutmix.yaml" \
    "b_v2_ablation_no_ema_cutmix_efficientnet_v2_s" \
    "$STEP2_LOG"
spot_notify_phone "AgriScan Step 2/5 Done" "No-EMA/CutMix ablation finished and synced." "default"

# ------------------------------------------------------------------------------
# Step 3: Lightweight Mobile-Ready Baseline (EfficientNet-B0) + Calibration
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 3/5: EfficientNet-B0 + Calibration"
STEP3_LOG="${LOG_DIR}/step3_efficientnet_b0.log"
: > "$STEP3_LOG"
echo "[*] [Step 3/5] b_v2_efficientnet_b0.yaml..." | tee -a "$STEP3_LOG"
run_spot_train_and_eval \
    "ml/configs/experiment/b_v2_efficientnet_b0.yaml" \
    "b_v2_light_efficientnet_b0" \
    "$STEP3_LOG" \
    "b_v2_light"
spot_notify_phone "AgriScan Step 3/5 Done" "EfficientNet-B0 training, eval, and calibration synced." "default"

# ------------------------------------------------------------------------------
# Step 4: 2x Horizontal-Flip TTA 3-Model Ensemble Evaluation
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 4/5: 2x TTA 3-Model Ensemble Evaluation"
STEP4_LOG="${LOG_DIR}/step4_ensemble_tta.log"
: > "$STEP4_LOG"
if [ -f "results/stage3/b_v2_ensemble_tta/.done" ] || [ -n "$(aws s3 ls "${S3_BUCKET}/results/stage3/b_v2_ensemble_tta/.done" 2>/dev/null || true)" ]; then
    echo "[*] [Step 4/5] [SKIP] 2x TTA ensemble evaluation already marked .done." | tee -a "$STEP4_LOG"
else
    echo "[*] [Step 4/5] Evaluating 3-model v2 ensemble with --tta..." | tee -a "$STEP4_LOG"
    for rdir in "$RESNET_RUN" "$EFFNET_RUN" "$VIT_RUN"; do
        if [ -d "${rdir}/eval" ] && [ ! -d "${rdir}/eval.__notta_bak" ]; then
            mv "${rdir}/eval" "${rdir}/eval.__notta_bak"
            TTA_BAK_DIRS+=("$rdir")
        fi
    done

    ACTIVE_SYNC_DIR="results/stage3/b_v2_ensemble_tta"
    run_step_logged "$STEP4_LOG" "results/stage3/b_v2_ensemble_tta" "$PYTHON_BIN" -u ml/evaluate.py \
        --run "$RESNET_RUN" \
        --run "$EFFNET_RUN" \
        --run "$VIT_RUN" \
        --ensemble \
        --tta \
        --sets "$EVAL_SETS" \
        --manifest "$MANIFEST" \
        --out "results/stage3/b_v2_ensemble_tta"

    restore_notta_evals
    touch "results/stage3/b_v2_ensemble_tta/.done"
    ACTIVE_SYNC_DIR=""
    sync_stage3 | tee -a "$STEP4_LOG"
    sync_logs
    spot_notify_phone "AgriScan Step 4/5 Done" "2x TTA 3-model ensemble evaluation synced." "default"
fi

# ------------------------------------------------------------------------------
# Step 5: Error Analysis (v2 Ensemble) & Grad-CAM Panels (v2 EfficientNetV2-S)
# ------------------------------------------------------------------------------
CURRENT_STEP="Step 5/5: Error Analysis & Grad-CAM"
STEP5_LOG="${LOG_DIR}/step5_error_analysis.log"
: > "$STEP5_LOG"
if [ -f "results/stage3/error_analysis_effnet_gradcam/.done" ] || [ -n "$(aws s3 ls "${S3_BUCKET}/results/stage3/error_analysis_effnet_gradcam/.done" 2>/dev/null || true)" ]; then
    echo "[*] [Step 5/5] [SKIP] Error analysis & Grad-CAM already marked .done." | tee -a "$STEP5_LOG"
else
    echo "[*] [Step 5/5] Running error analysis & Grad-CAM diagnostics..." | tee -a "$STEP5_LOG"

    if [ ! -f "results/stage3/b_v2_ensemble/predictions_field_test.csv" ] && [ ! -f "results/stage3/b_v2_ensemble/eval/predictions_field_test.csv" ]; then
        echo "[*] Syncing results/stage3/b_v2_ensemble/ from S3..." | tee -a "$STEP5_LOG"
        aws s3 sync "${S3_BUCKET}/results/stage3/b_v2_ensemble/" "results/stage3/b_v2_ensemble/" 2>&1 | tee -a "$STEP5_LOG"
    fi

    ACTIVE_SYNC_DIR="results/stage3"
    run_step_logged "$STEP5_LOG" "results/stage3" "$PYTHON_BIN" -u ml/analysis/error_analysis.py \
        --eval-dir "results/stage3/b_v2_ensemble" \
        --set "field_test" \
        --manifest "$MANIFEST" \
        --out "results/stage3/error_analysis_ensemble"

    run_step_logged "$STEP5_LOG" "results/stage3" "$PYTHON_BIN" -u ml/analysis/error_analysis.py \
        --eval-dir "${EFFNET_RUN}/eval" \
        --set "field_test" \
        --manifest "$MANIFEST" \
        --gradcam \
        --run "$EFFNET_RUN" \
        --out "results/stage3/error_analysis_effnet_gradcam"

    touch "results/stage3/error_analysis_effnet_gradcam/.done"
    ACTIVE_SYNC_DIR=""
    sync_stage3 | tee -a "$STEP5_LOG"
    sync_logs
    spot_notify_phone "AgriScan Step 5/5 Done" "Error analysis and Grad-CAM panels synced." "default"
fi

CURRENT_STEP="completed"
echo "[*] All 5 overnight extra steps completed successfully."
