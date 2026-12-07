#!/usr/bin/env bash
# ==============================================================================
# Script: Download LITA Vicuna-1.3-13B Pinned Checkpoint
# Pinned Revision: dbdd902734a7a51fde9e945532fa8eea536f9b19
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEST_DIR="${1:-${PKG_ROOT}/checkpoints/lita-vicuna-v1-3-13b}"
REPO_ID="deahuang/lita-vicuna-v1-3-13b"
REVISION="dbdd902734a7a51fde9e945532fa8eea536f9b19"

echo "=============================================================================="
echo "DOWNLOADING LITA VICUNA-13B CHECKPOINT"
echo "Repository  : ${REPO_ID}"
echo "Revision    : ${REVISION}"
echo "Destination : ${DEST_DIR}"
echo "=============================================================================="

mkdir -p "${DEST_DIR}"
PYTHON_BIN="${PYTHON_EXEC:-python3}"

"${PYTHON_BIN}" -c "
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

