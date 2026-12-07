#!/usr/bin/env bash
# ==============================================================================
# Download Script: LITA Vicuna-1.3-13B Pinned Checkpoint
# Pinned Revision: dbdd902734a7a51fde9e945532fa8eea536f9b19
# Destination: <repo>/checkpoints/lita-vicuna-v1-3-13b
# ==============================================================================

set -euo pipefail

DEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/checkpoints/lita-vicuna-v1-3-13b"
REPO_ID="deahuang/lita-vicuna-v1-3-13b"
REVISION="dbdd902734a7a51fde9e945532fa8eea536f9b19"

echo "=============================================================================="
echo "DOWNLOADING LITA VICUNA-13B CHECKPOINT"
echo "Repository : ${REPO_ID}"
echo "Revision   : ${REVISION}"
echo "Destination: ${DEST_DIR}"
echo "=============================================================================="

# Pre-flight: Check disk space (LITA weights ~25 GB)
AVAIL_GB=$(df -BG . | awk 'NR==2 {print $4}' | sed 's/G//')
echo "[Pre-flight] Available disk space: ${AVAIL_GB} GB"
if [ "${AVAIL_GB}" -lt 28 ]; then
    echo "[WARNING] Disk space is below 28 GB. Ensure the previous run completes before downloading."
fi

mkdir -p "${DEST_DIR}"

PYTHON_EXEC="$(command -v python3)"

"${PYTHON_EXEC}" -c "
from huggingface_hub import snapshot_download
import os

repo_id = '${REPO_ID}'
revision = '${REVISION}'
dest_dir = '${DEST_DIR}'

print(f'[HuggingFace] Downloading {repo_id} ({revision}) to {dest_dir}...')
snapshot_download(
    repo_id=repo_id,
    revision=revision,
    local_dir=dest_dir,
    local_dir_use_symlinks=False,
    resume_download=True
)
print('[SUCCESS] Download complete!')
"

echo "=============================================================================="
echo "[SUCCESS] LITA Checkpoint is ready at: ${DEST_DIR}"
echo "=============================================================================="

