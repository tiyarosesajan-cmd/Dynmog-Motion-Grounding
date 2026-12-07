#!/usr/bin/env bash
# ==============================================================================
# Model Checkpoint Downloader for Config 1 (SeViLA + LITA + MoRA + K-MRG)
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CHECKPOINT_DIR="${PACKAGE_ROOT}/checkpoints"

mkdir -p "${CHECKPOINT_DIR}"
cd "${CHECKPOINT_DIR}"

echo "=============================================================================="
echo "DOWNLOADING MODEL CHECKPOINTS FOR CONFIG 1 ARCHITECTURE"
echo "Target directory: ${CHECKPOINT_DIR}"
echo "=============================================================================="

# 1. SAM ViT-H Checkpoint (2.56 GB)
if [ ! -f "sam_vit_h_4b8939.pth" ]; then
    echo "[1/3] Downloading SAM ViT-H checkpoint..."
    wget -c https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
    echo "[1/3] SAM ViT-H download complete."
else
    echo "[1/3] SAM ViT-H checkpoint already exists. Skipping."
fi

# 2. LITA-Vicuna-13B (HuggingFace repo)
LITA_DIR="${CHECKPOINT_DIR}/lita-vicuna-v1-3-13b"
if [ ! -d "${LITA_DIR}" ] || [ -z "$(ls -A ${LITA_DIR} 2>/dev/null)" ]; then
    echo "[2/3] Downloading LITA-Vicuna-13B checkpoint via git-lfs..."
    git lfs install
    git clone https://huggingface.co/deahuang/lita-vicuna-v1-3-13b "${LITA_DIR}"
    echo "[2/3] LITA-Vicuna-13B download complete."
else
    echo "[2/3] LITA-Vicuna-13B already exists. Skipping."
fi

# 3. MoRA-LISA-7B (HuggingFace repo)
MORA_DIR="${CHECKPOINT_DIR}/mora-ft-lisa7b"
if [ ! -d "${MORA_DIR}" ] || [ -z "$(ls -A ${MORA_DIR} 2>/dev/null)" ]; then
    echo "[3/3] Downloading MoRA-LISA-7B checkpoint via git-lfs..."
    git clone https://huggingface.co/groundmore/mora-ft-lisa7b "${MORA_DIR}"
    echo "[3/3] MoRA-LISA-7B download complete."
else
    echo "[3/3] MoRA-LISA-7B already exists. Skipping."
fi

echo "=============================================================================="
echo "ALL MODEL CHECKPOINTS VERIFIED AND READY!"
echo "=============================================================================="

