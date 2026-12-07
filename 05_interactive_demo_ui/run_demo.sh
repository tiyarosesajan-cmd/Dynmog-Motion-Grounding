#!/usr/bin/env bash
# ==============================================================================
# One-Click Launch Script for Motion-Grounded Video Reasoning Live Demo UI
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONDA_PYTHON="${CONDA_PREFIX:-}/bin/python"

echo "=============================================================================="
echo "LAUNCHING MOTION-GROUNDED VIDEO REASONING DEMO (CONFIG 1)"
echo "App Directory: ${SCRIPT_DIR}"
echo "=============================================================================="

if [ ! -f "${CONDA_PYTHON}" ]; then
    echo "[WARNING] Conda python not found at ${CONDA_PYTHON}. Using default python3."
    PYTHON_CMD="python3"
else
    PYTHON_CMD="${CONDA_PYTHON}"
fi

export PYTHONPATH="${WORKSPACE_ROOT}:${SCRIPT_DIR}:${WORKSPACE_ROOT}/04_final_config1_pipeline:${WORKSPACE_ROOT}/core:${WORKSPACE_ROOT}/core/mora:${PYTHONPATH}"

echo "[INFO] Starting Gradio web server at http://127.0.0.1:7860"
exec ${PYTHON_CMD} "${SCRIPT_DIR}/app.py"

