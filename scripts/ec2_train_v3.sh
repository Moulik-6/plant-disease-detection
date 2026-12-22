#!/usr/bin/env bash
# ==============================================================================
# scripts/ec2_train_v3.sh
#
# Spot-safe Stage B2 runner on AWS EC2 (g6.xlarge L4):
#   1. Hydrates dataset_v2.tar (extract + delete .tar), data/v3_delta/,
#      data/manifest_v3.csv, and the three exact 38-class best.pth checkpoints
#      from s3://plantdoc-checkpoints-results-2026/.
#   2. Trains the 3 warm-start 102-class models sequentially:
#        - v3_bioclip2_vitl14 (frozen visual encoder probe, fastest)
#        - v3_effnetv2s_384   (EfficientNetV2-S @ 384px)
#        - v3_dinov2_vitb14_392 (DINOv2 ViT-B/14 @ 392px)
#   3. Immediately syncs each completed run's best.pth & logs to S3 and writes
#      a .done marker so Spot interruptions never lose completed work.
# ==============================================================================
set -euo pipefail

S3_BUCKET="${S3_BUCKET:-s3://plantdoc-checkpoints-results-2026}"
S3_BUCKET="${S3_BUCKET%/}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

echo "=== [1/4] Hydrating data assets from ${S3_BUCKET} ==="
mkdir -p data results runs

if [ ! -d "data/cache" ] || [ -z "$(ls -A data/cache 2>/dev/null || true)" ]; then
    TAR_FILE="data/dataset_v2.tar"
    echo "[*] Downloading ${S3_BUCKET}/data/dataset_v2.tar -> ${TAR_FILE}..."
    aws s3 cp "${S3_BUCKET}/data/dataset_v2.tar" "${TAR_FILE}" --only-show-errors
    FIRST_ENTRY="$((tar -tf "${TAR_FILE}" 2>/dev/null || true) | sed -n '1p')"
    if [[ "${FIRST_ENTRY}" == data/* || "${FIRST_ENTRY}" == ./data/* ]]; then
        EXTRACT_DIR="."
    else
        EXTRACT_DIR="data"
    fi
    echo "[*] Extracting ${TAR_FILE} -> ${EXTRACT_DIR}/ (first entry: '${FIRST_ENTRY}')..."
    tar -xf "${TAR_FILE}" -C "${EXTRACT_DIR}"
    rm -f "${TAR_FILE}"
else
    echo "[*] data/cache/ already populated; skipping dataset_v2.tar."
fi

aws s3 sync "${S3_BUCKET}/data/v3_delta/" data/ --only-show-errors
aws s3 cp "${S3_BUCKET}/data/manifest_v3.csv" data/manifest_v3.csv --only-show-errors

echo "=== [2/4] Hydrating 38-class warm-start best.pth checkpoints ==="
WARM_CKPTS=(
    "runs/b_v2_efficientnet_v2_s/20261201_131239/best.pth"
    "runs/t2_dinov2_vitb14_vit_base_patch14_dinov2/20261220_082749/best.pth"
    "runs/t2_bioclip2_probe_bioclip2_vit_l14/20261220_062806/best.pth"
)
for ckpt in "${WARM_CKPTS[@]}"; do
    if [ ! -f "$ckpt" ]; then
        mkdir -p "$(dirname "$ckpt")"
        echo "[*] Downloading ${S3_BUCKET}/${ckpt}..."
        aws s3 cp "${S3_BUCKET}/${ckpt}" "$ckpt" --only-show-errors
    else
        echo "[*] Found local warm-start checkpoint: $ckpt"
    fi
done

echo "=== [3/4] Running Stage B2 sequential 102-class training ==="
EXPERIMENTS=(
    "v3_bioclip2_vitl14|ml/configs/experiment/v3_bioclip2_vitl14.yaml|runs/v3_bioclip2_vitl14_bioclip2_vit_l14"
    "v3_effnetv2s_384|ml/configs/experiment/v3_effnetv2s_384.yaml|runs/v3_effnetv2s_384_efficientnet_v2_s"
    "v3_dinov2_vitb14_392|ml/configs/experiment/v3_dinov2_vitb14_392.yaml|runs/v3_dinov2_vitb14_392_vit_base_patch14_dinov2"
)

SUMMARY_FILE="runs/v3_checkpoints.txt"
: > "$SUMMARY_FILE"

for entry in "${EXPERIMENTS[@]}"; do
    IFS='|' read -r exp_name cfg_path group_dir <<< "$entry"

    # Skip if already completed on S3
    if aws s3 ls "${S3_BUCKET}/${group_dir}/.done" >/dev/null 2>&1; then
        echo "[SKIP] ${exp_name} already completed on S3 (${group_dir}/.done)."
        mkdir -p "${group_dir}"
        aws s3 cp "${S3_BUCKET}/${group_dir}/.done" "${group_dir}/.done" --only-show-errors
        latest_run="$(tr -d '\r\n' < "${group_dir}/.done")"
        if [ -z "$latest_run" ]; then
            echo "[ERROR] Empty .done marker for ${exp_name} at ${S3_BUCKET}/${group_dir}/.done" >&2
            exit 1
        fi
        if [ ! -f "${latest_run}/best.pth" ]; then
            echo "[HYDRATE] Downloading ${S3_BUCKET}/${latest_run}/ -> ${latest_run}/ ..."
            mkdir -p "${latest_run}"
            aws s3 sync "${S3_BUCKET}/${latest_run}/" "${latest_run}/" \
                --exclude "*.tmp" --exclude "*last.pth" --only-show-errors
        fi
        echo "${exp_name}=${latest_run}" >> "$SUMMARY_FILE"
        continue
    fi

    echo "------------------------------------------------------------------"
    echo "[START] ${exp_name} (${cfg_path}) @ $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "------------------------------------------------------------------"
    "$PYTHON_BIN" -u ml/train.py --exp "$cfg_path"

    # Find newest timestamped run dir for this experiment
    latest_run="$(find "$group_dir" -mindepth 1 -maxdepth 1 -type d | sort -r | head -n 1)"
    if [ -z "$latest_run" ] || [ ! -f "${latest_run}/best.pth" ]; then
        echo "[ERROR] Missing best.pth after training ${exp_name} in ${group_dir}" >&2
        exit 1
    fi

    # Immediately sync completed run (best.pth, logs, config, metrics) to S3
    echo "[SYNC] Uploading ${latest_run}/ -> ${S3_BUCKET}/${latest_run}/ ..."
    aws s3 sync "${latest_run}/" "${S3_BUCKET}/${latest_run}/" \
        --exclude "*.tmp" --exclude "*last.pth" --only-show-errors

    # Write completion marker locally and on S3
    echo "${latest_run}" > "${group_dir}/.done"
    aws s3 cp "${group_dir}/.done" "${S3_BUCKET}/${group_dir}/.done" --only-show-errors
    echo "${exp_name}=${latest_run}" >> "$SUMMARY_FILE"
    echo "[DONE] ${exp_name} synced to ${S3_BUCKET}/${latest_run}/"
done

echo "=== [4/4] All Stage B2 runs complete ==="
cat "$SUMMARY_FILE"
aws s3 cp "$SUMMARY_FILE" "${S3_BUCKET}/runs/v3_checkpoints.txt" --only-show-errors
echo "=== Stage B2 finished cleanly! Ready for Stage B3 (eval_v3_ensemble.py & export_3fam_onnx.py). ==="
