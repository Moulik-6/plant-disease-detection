#!/usr/bin/env bash
# ==============================================================================
# scripts/ec2_build_and_verify_v3.sh
#
# Runs on AWS EC2 to:
#   1. Download and extract s3://.../data/dataset_v2.tar (9.4 GiB) into the
#      detected root (`.` if entries start with `data/`, else `data/`), then
#      delete the local .tar to save disk space.
#   2. Sync s3://.../data/v3_delta/ into data/.
#   3. Execute scripts/build_manifest_v3.py --max-train-per-class 1200.
#   4. Upload data/manifest_v3.csv and results/manifest_v3_audit.json to S3.
#   5. Print the audit summary and STOP for human review before Stage B2 training.
# ==============================================================================
set -euo pipefail

S3_BUCKET="${S3_BUCKET:-s3://plantdoc-checkpoints-results-2026}"
S3_BUCKET="${S3_BUCKET%/}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

echo "=== [1/4] Hydrating base v2 tar + v3 delta from ${S3_BUCKET} ==="
mkdir -p data results

if [ ! -d "data/cache" ] || [ -z "$(ls -A data/cache 2>/dev/null || true)" ]; then
    TAR_FILE="data/dataset_v2.tar"
    echo "[*] Downloading ${S3_BUCKET}/data/dataset_v2.tar -> ${TAR_FILE}..."
    aws s3 cp "${S3_BUCKET}/data/dataset_v2.tar" "${TAR_FILE}" --only-show-errors

    FIRST_ENTRY="$((tar -tf "${TAR_FILE}" 2>/dev/null || true) | sed -n '1p')"
    echo "[*] Detected first tar entry: '${FIRST_ENTRY}'"
    if [[ "${FIRST_ENTRY}" == data/* || "${FIRST_ENTRY}" == ./data/* ]]; then
        EXTRACT_DIR="."
    else
        EXTRACT_DIR="data"
    fi
    echo "[*] Extracting ${TAR_FILE} -> ${EXTRACT_DIR}/ ..."
    tar -xf "${TAR_FILE}" -C "${EXTRACT_DIR}"
    echo "[*] Removing ${TAR_FILE} to free disk space..."
    rm -f "${TAR_FILE}"
else
    echo "[*] data/cache/ already populated; skipping dataset_v2.tar download."
fi

if [ ! -f "data/manifest_v2.csv" ]; then
    aws s3 cp "${S3_BUCKET}/data/manifest_v2.csv" data/manifest_v2.csv --only-show-errors
fi

echo "[*] Syncing ${S3_BUCKET}/data/v3_delta/ -> data/ ..."
aws s3 sync "${S3_BUCKET}/data/v3_delta/" data/ --only-show-errors

# Sync latest v3 configs & builder script
aws s3 cp "${S3_BUCKET}/ml/configs/labels/unified_classes_v3.yaml" ml/configs/labels/unified_classes_v3.yaml --only-show-errors
aws s3 cp "${S3_BUCKET}/ml/configs/mappings/external_crops_v3_map.yaml" ml/configs/mappings/external_crops_v3_map.yaml --only-show-errors
aws s3 cp "${S3_BUCKET}/scripts/build_manifest_v3.py" scripts/build_manifest_v3.py --only-show-errors

echo "=== [2/4] Building data/manifest_v3.csv (max-train-per-class=1200) ==="
"$PYTHON_BIN" -u scripts/build_manifest_v3.py \
    --base-manifest data/manifest_v2.csv \
    --classes-v3 ml/configs/labels/unified_classes_v3.yaml \
    --mapping-v3 ml/configs/mappings/external_crops_v3_map.yaml \
    --pw-v2-dir data/plantwild_v2/plantwild_v2 \
    --output-manifest data/manifest_v3.csv \
    --output-audit results/manifest_v3_audit.json \
    --max-train-per-class 1200 \
    --phash-threshold 4

echo "=== [3/4] Uploading manifest_v3.csv & manifest_v3_audit.json -> ${S3_BUCKET} ==="
aws s3 cp data/manifest_v3.csv "${S3_BUCKET}/data/manifest_v3.csv" --only-show-errors
aws s3 cp results/manifest_v3_audit.json "${S3_BUCKET}/results/manifest_v3_audit.json" --only-show-errors

echo "=== [4/4] Audit Summary ==="
"$PYTHON_BIN" -c "
import json
a = json.load(open('results/manifest_v3_audit.json'))
print('Total rows:      ', a['total_rows'])
print('Total classes:   ', a['total_classes'], '(expected', a['expected_classes'], ')')
print('Split counts:    ', a['split_counts'])
print('Source counts:   ', a['source_counts'])
print('Aug dropped:     ', a['aug_filenames_dropped'])
print('Dedup stats:     ', a['dedup_stats'])
print('Capped classes:  ', a['capped_classes'])
print('Assertions:      ', a['assertions'])
print('ALL PASSED:      ', a['all_assertions_passed'])
"
echo "=== DONE. STOPPING FOR REVIEW BEFORE STAGE B2 TRAINING. ==="
