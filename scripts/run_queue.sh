#!/usr/bin/env bash
# ==============================================================================
# scripts/run_queue.sh
#
# Spot-hardened sequential execution queue runner reading experiment jobs from
# a text file.
#
# Usage:
#   ./scripts/run_queue.sh <queue_file>
#
# Example:
#   export S3_BUCKET="s3://plantdoc-checkpoints-results-2026"
#   export AUTO_TERMINATE=1
#   ./scripts/run_queue.sh scripts/queues/stage2_main.txt
#
# Queue File Format:
#   <experiment_name>:<architecture> [optional extra --set arguments]
#   Lines starting with '#' or empty lines are ignored.
#
# Optional Environment Overrides:
#   S3_BUCKET               Target S3 bucket (name or s3://... URI)
#   PER_RUN_TIMEOUT         Per-run timeout (default: 4h)
#   SPOT_SYNC_INTERVAL_SEC  Periodic S3 sync interval including last.pth (default: 300)
#   SPOT_POLL_INTERVAL_SEC  EC2 Spot IMDSv2 interruption poll interval (default: 15)
#   KEEP_LAST_ON_DONE       Keep last.pth in S3 after .done (default: 0)
#   SHUTDOWN                Set to 1 to run sudo shutdown -h now on EXIT (default: 0)
#   AUTO_SHUTDOWN           Alias for SHUTDOWN (default: 0)
#   AUTO_TERMINATE          Set to 1 to call ec2 terminate-instances on EXIT (default: 0)
#   NTFY_TOPIC              Optional ntfy.sh topic for phone alerts
#   LOG_DIR                 Local queue log directory (default: logs/queue)
#   PYTHON_BIN              Python executable override
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

# shellcheck source=scripts/spot_helpers.sh
source "${SCRIPT_DIR}/spot_helpers.sh"

if [ "$#" -lt 1 ]; then
    echo "ERROR: Queue file argument is required." >&2
    echo "Usage: $0 <queue_file>" >&2
    echo "Example: $0 scripts/queues/stage2_main.txt" >&2
    exit 1
fi

QUEUE_FILE="$1"
if [ ! -f "$QUEUE_FILE" ]; then
    echo "ERROR: Specified queue file does not exist: ${QUEUE_FILE}" >&2
    exit 1
fi

if [ -z "${S3_BUCKET:-}" ]; then
    echo "ERROR: S3_BUCKET environment variable must be specified." >&2
    echo "Example: export S3_BUCKET=s3://plantdoc-checkpoints-results-2026" >&2
    exit 1
fi

S3_BUCKET="$(spot_normalize_s3_bucket "$S3_BUCKET")"
PYTHON_BIN="$(spot_detect_python)"
PER_RUN_TIMEOUT="${PER_RUN_TIMEOUT:-4h}"
SHUTDOWN="${SHUTDOWN:-${AUTO_SHUTDOWN:-0}}"
AUTO_TERMINATE="${AUTO_TERMINATE:-0}"
LOG_DIR="${LOG_DIR:-logs/queue}"
ACTIVE_RUN_GROUP=""
CURRENT_STEP="init"

mkdir -p "$LOG_DIR" "runs"

resolve_group_name() {
    local exp="$1"
    local arch="$2"
    local extra_sets="$3"
    local exp_yaml="ml/configs/experiment/${exp}.yaml"
    local resolved_exp="$exp"

    # Respect exp_name=... override in extra_sets, else YAML exp_name if present
    local override_exp=""
    override_exp="$(printf '%s\n' "$extra_sets" | tr ' ' '\n' | sed -n 's/^exp_name=//p' | tail -n 1 || true)"
    if [ -n "$override_exp" ]; then
        resolved_exp="$override_exp"
    elif [ -f "$exp_yaml" ]; then
        local yaml_exp=""
        yaml_exp="$(awk -F: '/^[[:space:]]*exp_name:[[:space:]]*/ {val=$2; gsub(/["'\''[:space:]#].*/, "", val); print val; exit}' "$exp_yaml" || true)"
        if [ -n "$yaml_exp" ]; then
            resolved_exp="$yaml_exp"
        fi
    fi
    printf '%s_%s\n' "$resolved_exp" "$arch"
}

handle_signal() {
    local sig="$1"
    echo "[!] Received signal ${sig} during '${CURRENT_STEP}'. Stopping active child and syncing last.pth..." >&2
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
    echo "================================================================================"
    echo "[*] Queue exiting (status: ${exit_status}) during '${CURRENT_STEP}' at $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    if [ -n "${ACTIVE_RUN_GROUP:-}" ] && [ -d "${ACTIVE_RUN_GROUP}" ]; then
        spot_sync_active_path "$S3_BUCKET" "$ACTIVE_RUN_GROUP" || true
    else
        spot_sync_active_path "$S3_BUCKET" "runs" || true
    fi
    aws s3 sync "${LOG_DIR}/" "${S3_BUCKET}/${LOG_DIR}/" --exclude "*.tmp" || true

    if [ "$exit_status" -eq 0 ]; then
        spot_notify_phone \
            "AgriScan Queue Complete" \
            "Queue ${QUEUE_FILE} finished cleanly (AUTO_TERMINATE=${AUTO_TERMINATE}, SHUTDOWN=${SHUTDOWN})." \
            "default"
    else
        spot_notify_phone \
            "AgriScan Queue Stopped" \
            "Queue ${QUEUE_FILE} exited (${exit_status}) during '${CURRENT_STEP}'. Active last.pth synced to ${S3_BUCKET}." \
            "urgent"
    fi

    spot_auto_terminate "$SHUTDOWN" "$AUTO_TERMINATE"
    echo "================================================================================"
}
trap 'handle_signal TERM' TERM
trap 'handle_signal INT' INT
trap cleanup EXIT

echo "================================================================================"
echo "Starting Spot-Hardened Experiment Queue"
echo "Queue File:       ${QUEUE_FILE}"
echo "Python:           ${PYTHON_BIN}"
echo "Target S3 Bucket: ${S3_BUCKET}/runs/"
echo "Per-run Timeout:  ${PER_RUN_TIMEOUT}"
echo "Spot Sync Sec:    ${SPOT_SYNC_INTERVAL_SEC:-300}"
echo "Auto Shutdown:    ${SHUTDOWN} | Auto Terminate: ${AUTO_TERMINATE}"
echo "================================================================================"

while IFS= read -r line || [ -n "$line" ]; do
    line="$(echo "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
    if [ -z "$line" ] || [[ "$line" =~ ^# ]]; then
        continue
    fi

    exp_arch="${line%% *}"
    extra_sets="${line#"$exp_arch"}"
    extra_sets="$(echo "$extra_sets" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"

    if [[ "$exp_arch" != *:* ]]; then
        echo "ERROR: Malformed queue line: '${line}'. Expected format: 'experiment:architecture [extra_sets]'" >&2
        exit 1
    fi

    exp="${exp_arch%%:*}"
    arch="${exp_arch##*:}"
    group_name="$(resolve_group_name "$exp" "$arch" "$extra_sets")"
    group_dir="runs/${group_name}"
    legacy_marker="runs/${exp}_${arch}/.done"
    marker_file="${group_dir}/.done"

    if [ -f "$legacy_marker" ]; then
        echo "[*] [SKIP] ${exp} (${arch}) already completed (${legacy_marker})."
        continue
    fi

    CURRENT_STEP="resolve ${group_name}"
    resume_dir=""
    resolve_rc=0
    resume_dir="$(spot_resolve_or_pull_resume "$S3_BUCKET" "$group_dir")" || resolve_rc=$?
    if [ "$resolve_rc" -eq 2 ]; then
        echo "[*] [SKIP] ${exp} (${arch}) already completed (.done found locally or on S3 in ${group_dir})."
        continue
    fi

    echo "--------------------------------------------------------------------------------"
    if [ "$resolve_rc" -eq 0 ] && [ -n "$resume_dir" ]; then
        echo "[*] [RESUME] Resuming ${exp} | Architecture: ${arch} from ${resume_dir}/last.pth"
        cmd_args=(
            "$PYTHON_BIN" -u ml/train.py
            --resume "$resume_dir"
        )
    else
        echo "[*] [RUN] Starting: ${exp} | Architecture: ${arch} (group: ${group_dir})"
        cmd_args=(
            "$PYTHON_BIN" -u ml/train.py
            --exp "ml/configs/experiment/${exp}.yaml"
            --set "model.architecture=${arch}"
        )
    fi

    if [ -n "$extra_sets" ]; then
        echo "[*] [RUN] Additional parameters: ${extra_sets}"
        read -r -a extra_arr <<< "$extra_sets"
        cmd_args+=("${extra_arr[@]}")
    fi
    echo "[*] Time: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "--------------------------------------------------------------------------------"

    mkdir -p "$group_dir"
    ACTIVE_RUN_GROUP="$group_dir"
    CURRENT_STEP="train ${group_name}"
    step_log="${LOG_DIR}/${group_name}.log"

    run_rc=0
    spot_run_with_sync "$S3_BUCKET" "$group_dir" "$PER_RUN_TIMEOUT" "$step_log" "${S3_BUCKET}/${LOG_DIR}" "${cmd_args[@]}" || run_rc=$?
    if [ "$run_rc" -ne 0 ]; then
        echo "[!] [FAIL/INTERRUPTED] ${group_name} exited with code ${run_rc}. Active last.pth preserved (no .done)." >&2
        exit "$run_rc"
    fi

    latest_run_dir="$(spot_find_local_file_latest_dir "$group_dir" "best.pth" || true)"
    if [ -n "$latest_run_dir" ]; then
        touch "${latest_run_dir}/.done"
        spot_sync_completed_run "$S3_BUCKET" "$latest_run_dir"
    fi
    touch "$marker_file"
    aws s3 cp "$marker_file" "${S3_BUCKET}/${marker_file}" >/dev/null 2>&1 || true
    ACTIVE_RUN_GROUP=""
    echo "[*] [DONE] Completed ${exp} (${arch}). Marker created: ${marker_file}"

done < "$QUEUE_FILE"

CURRENT_STEP="completed"
echo "================================================================================"
echo "[*] All experiments in queue '${QUEUE_FILE}' processed."
echo "================================================================================"
