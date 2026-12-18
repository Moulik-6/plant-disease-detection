#!/usr/bin/env bash
# ==============================================================================
# scripts/spot_helpers.sh
#
# Shared AWS EC2 Spot resilience helpers for AgriScan training runners:
#   - S3 bucket URI normalization & Python binary discovery
#   - EC2 IMDSv2 token/metadata queries & 2-minute Spot interruption detection
#   - Periodic + interruption-triggered S3 sync INCLUDING last.pth (excluding *.tmp)
#   - Completed-run S3 sync (with optional last.pth pruning on .done)
#   - Local / S3 last.pth auto-resume discovery & .done skip check
#   - Hardened auto-terminate via EC2 TerminateInstances + shutdown fallback
# ==============================================================================

spot_normalize_s3_bucket() {
    local raw="${1:-}"
    raw="${raw%/}"
    if [ -z "$raw" ]; then
        return 1
    fi
    if [[ "$raw" != s3://* ]]; then
        raw="s3://${raw}"
    fi
    printf '%s\n' "$raw"
}

spot_detect_python() {
    if [ -n "${PYTHON_BIN:-}" ]; then
        printf '%s\n' "$PYTHON_BIN"
    elif [ -x ".venv/bin/python" ]; then
        printf '%s\n' ".venv/bin/python"
    elif command -v python >/dev/null 2>&1; then
        printf '%s\n' "python"
    else
        printf '%s\n' "python3"
    fi
}

spot_notify_phone() {
    local title="$1"
    local message="$2"
    local priority="${3:-default}"
    if [ -z "${NTFY_TOPIC:-}" ]; then
        return 0
    fi
    curl -fsS --connect-timeout 2 --max-time 10 \
        -H "Title: $title" \
        -H "Priority: $priority" \
        -d "$message" \
        "https://ntfy.sh/${NTFY_TOPIC}" >/dev/null 2>&1 || true
}

spot_imds_token() {
    curl -fsS --connect-timeout 1 --max-time 2 -X PUT \
        "http://169.254.169.254/latest/api/token" \
        -H "X-aws-ec2-metadata-token-ttl-seconds: 21600" 2>/dev/null
}

spot_imds_get() {
    local path="$1"
    local token
    token="$(spot_imds_token)" || return 1
    [ -n "$token" ] || return 1
    curl -fsS --connect-timeout 1 --max-time 2 \
        -H "X-aws-ec2-metadata-token: ${token}" \
        "http://169.254.169.254/latest/meta-data/${path}" 2>/dev/null
}

spot_check_interruption() {
    local action_json
    action_json="$(spot_imds_get "spot/instance-action" || true)"
    if [ -n "$action_json" ]; then
        printf '%s\n' "$action_json"
        return 0
    fi
    return 1
}

spot_sync_active_path() {
    local s3_bucket="$1"
    local local_path="${2:-runs}"
    local clean_path="${local_path%/}"
    [ -d "$clean_path" ] || return 0
    echo "[*] [SPOT SYNC] Syncing ${clean_path}/ -> ${s3_bucket}/${clean_path}/ (including last.pth)..."
    aws s3 sync "${clean_path}/" "${s3_bucket}/${clean_path}/" --exclude "*.tmp"
}

spot_sync_completed_run() {
    local s3_bucket="$1"
    local run_dir="${2%/}"
    local keep_last="${3:-${KEEP_LAST_ON_DONE:-0}}"
    [ -d "$run_dir" ] || return 0

    if [ "$keep_last" = "1" ]; then
        echo "[*] [SYNC] Syncing completed ${run_dir}/ -> ${s3_bucket}/${run_dir}/ (keeping last.pth)"
        aws s3 sync "${run_dir}/" "${s3_bucket}/${run_dir}/" --exclude "*.tmp"
    else
        echo "[*] [SYNC] Syncing completed ${run_dir}/ -> ${s3_bucket}/${run_dir}/ (excluding *last.pth)"
        aws s3 sync "${run_dir}/" "${s3_bucket}/${run_dir}/" --exclude "*.tmp" --exclude "*last.pth"
        # Clean up any temporary last.pth pushed to S3 during periodic/interrupted Spot syncs
        aws s3 rm "${s3_bucket}/${run_dir}/last.pth" >/dev/null 2>&1 || true
    fi
}

spot_find_local_file_latest_dir() {
    local group_dir="${1%/}"
    local target_file="$2"
    local cand
    [ -d "$group_dir" ] || return 1
    while IFS= read -r cand; do
        cand="${cand%/}"
        if [ -f "${cand}/${target_file}" ]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done < <(find "$group_dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort -r)
    return 1
}

# Resolves run state for a group directory (e.g. runs/b_v2_resnet50):
#   return 0 -> prints run_dir containing last.pth (local or pulled from S3) for --resume
#   return 2 -> already completed (.done exists locally or on S3)
#   return 1 -> fresh run required
spot_resolve_or_pull_resume() {
    local s3_bucket="$1"
    local group_dir="${2%/}"

    if [ -f "${group_dir}/.done" ] || compgen -G "${group_dir}/*/.done" > /dev/null 2>&1; then
        return 2
    fi

    # Check S3 for .done marker (supports resuming queue on a brand-new Spot instance)
    if aws s3 ls "${s3_bucket}/${group_dir}/" --recursive 2>/dev/null | grep -qE '(^|/)\.done$'; then
        echo "[*] Found completed .done marker on S3 for ${group_dir}; syncing outputs..." >&2
        mkdir -p "$group_dir"
        aws s3 sync "${s3_bucket}/${group_dir}/" "${group_dir}/" --exclude "*.tmp" --exclude "*last.pth" >&2 || true
        return 2
    fi

    local local_resume=""
    if local_resume="$(spot_find_local_file_latest_dir "$group_dir" "last.pth")"; then
        printf '%s\n' "$local_resume"
        return 0
    fi

    # Check S3 timestamp subdirectories (newest first) for last.pth
    local ts
    while IFS= read -r ts; do
        [ -n "$ts" ] || continue
        if [ -n "$(aws s3 ls "${s3_bucket}/${group_dir}/${ts}/last.pth" 2>/dev/null || true)" ]; then
            echo "[*] Pulling interrupted Spot checkpoint ${s3_bucket}/${group_dir}/${ts}/ -> ${group_dir}/${ts}/..." >&2
            mkdir -p "${group_dir}/${ts}"
            aws s3 sync "${s3_bucket}/${group_dir}/${ts}/" "${group_dir}/${ts}/" --exclude "*.tmp" >&2
            if [ -f "${group_dir}/${ts}/last.pth" ]; then
                printf '%s\n' "${group_dir}/${ts}"
                return 0
            fi
        fi
    done < <(
        aws s3 ls "${s3_bucket}/${group_dir}/" 2>/dev/null \
            | awk '/PRE / {sub(/\/$/, "", $2); if ($2 != "eval") print $2}' \
            | sort -r || true
    )

    return 1
}

# Runs a command with timeout, periodic S3 sync (including last.pth), and Spot interruption polling.
# Usage: spot_run_with_sync <s3_bucket> <sync_dir> <timeout_spec> <log_file_or_empty> <log_sync_s3_or_empty> <cmd...>
# Sets global SPOT_INTERRUPTED=1 and returns 143 if Spot interruption or termination signal occurs.
SPOT_ACTIVE_CHILD_PID=""
SPOT_INTERRUPTED=0

spot_run_with_sync() {
    local s3_bucket="$1"
    local sync_dir="$2"
    local timeout_spec="$3"
    local log_file="$4"
    local log_s3_prefix="$5"
    shift 5

    local poll_sec="${SPOT_POLL_INTERVAL_SEC:-15}"
    local sync_sec="${SPOT_SYNC_INTERVAL_SEC:-300}"
    if [ "$poll_sec" -lt 5 ] 2>/dev/null; then poll_sec=5; fi
    if [ "$sync_sec" -lt 30 ] 2>/dev/null; then sync_sec=30; fi

    SPOT_INTERRUPTED=0
    local -a runner_cmd=("$@")
    if [ -n "$timeout_spec" ] && [ "$timeout_spec" != "0" ] && command -v timeout >/dev/null 2>&1; then
        runner_cmd=(timeout --signal=TERM --kill-after=30 "$timeout_spec" "$@")
    fi

    local tail_pid=""
    if [ -n "$log_file" ]; then
        mkdir -p "$(dirname "$log_file")"
        "${runner_cmd[@]}" >> "$log_file" 2>&1 &
        SPOT_ACTIVE_CHILD_PID=$!
        tail -n +1 -f "$log_file" &
        tail_pid=$!
    else
        "${runner_cmd[@]}" &
        SPOT_ACTIVE_CHILD_PID=$!
    fi

    local last_sync_ts
    last_sync_ts="$(date +%s)"

    while kill -0 "$SPOT_ACTIVE_CHILD_PID" 2>/dev/null; do
        sleep "$poll_sec" &
        wait $! 2>/dev/null || true
        if ! kill -0 "$SPOT_ACTIVE_CHILD_PID" 2>/dev/null; then
            break
        fi

        local spot_notice=""
        if spot_notice="$(spot_check_interruption)"; then
            SPOT_INTERRUPTED=1
            echo "[!] [SPOT] Interruption notice received: ${spot_notice}" >&2
            spot_notify_phone \
                "AgriScan Spot Interruption" \
                "AWS Spot interruption notice (${spot_notice}). Flushing last.pth to ${s3_bucket}." \
                "urgent"
            kill -TERM "$SPOT_ACTIVE_CHILD_PID" 2>/dev/null || true
            # Wait briefly for graceful stop, then force kill so S3 sync finishes inside 2-min window
            local waited=0
            while kill -0 "$SPOT_ACTIVE_CHILD_PID" 2>/dev/null && [ "$waited" -lt 20 ]; do
                sleep 1
                waited=$((waited + 1))
            done
            kill -KILL "$SPOT_ACTIVE_CHILD_PID" 2>/dev/null || true
            break
        fi

        local now_ts
        now_ts="$(date +%s)"
        if [ $((now_ts - last_sync_ts)) -ge "$sync_sec" ]; then
            spot_sync_active_path "$s3_bucket" "$sync_dir" || true
            if [ -n "$log_file" ] && [ -n "$log_s3_prefix" ]; then
                aws s3 sync "$(dirname "$log_file")/" "${log_s3_prefix%/}/" --exclude "*.tmp" >/dev/null 2>&1 || true
            fi
            last_sync_ts="$now_ts"
        fi
    done

    local rc=0
    wait "$SPOT_ACTIVE_CHILD_PID" || rc=$?
    SPOT_ACTIVE_CHILD_PID=""

    if [ -n "$tail_pid" ]; then
        kill "$tail_pid" 2>/dev/null || true
        wait "$tail_pid" 2>/dev/null || true
    fi

    if [ "$SPOT_INTERRUPTED" = "1" ]; then
        spot_sync_active_path "$s3_bucket" "$sync_dir" || true
        if [ -n "$log_file" ] && [ -n "$log_s3_prefix" ]; then
            aws s3 sync "$(dirname "$log_file")/" "${log_s3_prefix%/}/" --exclude "*.tmp" || true
        fi
        return 143
    fi

    return "$rc"
}

spot_auto_terminate() {
    local auto_shutdown="${1:-0}"
    local auto_terminate="${2:-0}"

    if [ "$auto_terminate" = "1" ]; then
        local instance_id region
        instance_id="$(spot_imds_get "instance-id" || true)"
        region="$(spot_imds_get "placement/region" || true)"
        if [ -z "$region" ]; then
            local az
            az="$(spot_imds_get "placement/availability-zone" || true)"
            region="${az%?}"
        fi
        if [ -n "$instance_id" ] && [ -n "$region" ]; then
            echo "[*] AUTO_TERMINATE=1 set. Terminating EC2 instance ${instance_id} in ${region}..."
            if aws ec2 terminate-instances --region "$region" --instance-ids "$instance_id"; then
                return 0
            fi
            echo "[!] aws ec2 terminate-instances failed; falling back to shutdown -h now..." >&2
        else
            echo "[!] Could not resolve EC2 instance-id/region via IMDSv2; falling back to shutdown -h now..." >&2
        fi
        sudo shutdown -h now || true
        return 0
    fi

    if [ "$auto_shutdown" = "1" ]; then
        echo "[*] SHUTDOWN/AUTO_SHUTDOWN=1 set. Initiating poweroff..."
        sudo shutdown -h now || true
    else
        echo "[*] Auto-shutdown/termination disabled (SHUTDOWN=${auto_shutdown}, AUTO_TERMINATE=${auto_terminate})."
    fi
}
