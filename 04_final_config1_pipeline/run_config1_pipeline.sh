#!/usr/bin/env bash
# ==============================================================================
# One-Click Master Runner for Config 1 (SeViLA + LITA + MoRA + K-MRG)
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=============================================================================="
echo "LAUNCHING CONFIG 1 SPATIOTEMPORAL PIPELINE"
echo "Package Root: ${PACKAGE_ROOT}"
echo "=============================================================================="

# 1. Check Python environment
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] python3 not found. Please activate your conda environment (e.g., conda activate groundmore)."
    exit 1
fi

# 2. Check for checkpoints
CHECKPOINTS_DIR="${PACKAGE_ROOT}/checkpoints"
SAM_PTH="${CHECKPOINTS_DIR}/sam_vit_h_4b8939.pth"
if [ ! -f "${SAM_PTH}" ]; then
    echo "[INFO] Checkpoint ${SAM_PTH} not found. Running automatic downloader..."
    bash "${SCRIPT_DIR}/download_checkpoints.sh"
fi

# 3. Launch Master Evaluation
echo "[INFO] Running Config 1 Evaluation on Benchmark..."
export PYTHONPATH="${PACKAGE_ROOT}/core/mora:${PACKAGE_ROOT}/core:${PYTHONPATH}"

META_FILE="${PACKAGE_ROOT}/data/test_v2.json"
[ ! -f "${META_FILE}" ] && META_FILE="${PACKAGE_ROOT}/../MoRA/test_v2.json"

VIDEO_ROOT="${PACKAGE_ROOT}/data/groundmore_videos"
[ ! -d "${VIDEO_ROOT}" ] && VIDEO_ROOT="${PACKAGE_ROOT}/../MoRA/groundmore_videos"

PRED_DIR="${PACKAGE_ROOT}/outputs"
[ ! -d "${PRED_DIR}" ] && PRED_DIR="${PACKAGE_ROOT}/../experiments/sevila_lita_mora/outputs/full_run"

python3 "${SCRIPT_DIR}/evaluate_config1.py" \
    --meta_file "${META_FILE}" \
    --video_root "${VIDEO_ROOT}" \
    --pred_dir "${PRED_DIR}" \
    --lita_cache "${SCRIPT_DIR}/cache/lita_timestamps_cache.json" \
    --sevila_cache "${SCRIPT_DIR}/cache/selected_keyframes_cache.json" \
    --output_dir "${SCRIPT_DIR}/results" \
    --dur_thr 4.0 \
    --num_workers 16

echo "=============================================================================="
echo "CONFIG 1 EVALUATION COMPLETE! RESULTS SAVED IN ${SCRIPT_DIR}/results"
echo "=============================================================================="

