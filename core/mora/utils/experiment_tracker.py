import os
import sys
import json
import time
import subprocess
import platform
from typing import Dict, Any, Optional

try:
    import torch
except ImportError:
    torch = None


def get_git_info(cwd: str = ".") -> Dict[str, Any]:
    """Retrieves current Git commit, branch, and status."""
    git_info = {
        "commit": "unknown",
        "branch": "unknown",
        "commit_message": "",
        "is_dirty": False,
    }
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode().strip()
        git_info["commit"] = commit

        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode().strip()
        git_info["branch"] = branch

        msg = subprocess.check_output(
            ["git", "log", "-1", "--pretty=%B"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode().strip()
        git_info["commit_message"] = msg

        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode().strip()
        git_info["is_dirty"] = len(status) > 0
    except Exception:
        pass
    return git_info


def get_environment_info() -> Dict[str, Any]:
    """Retrieves environment details, packages, and hardware."""
    packages = {}
    for pkg in ["torch", "torchvision", "transformers", "peft", "bitsandbytes", "scipy", "skimage"]:
        try:
            m = __import__(pkg)
            packages[pkg] = getattr(m, "__version__", "installed")
        except Exception:
            packages[pkg] = "not_installed"

    cuda_info = {
        "available": False,
        "device_count": 0,
        "device_name": "none",
        "compute_capability": "none",
        "torch_cuda_version": "none",
    }
    if torch and torch.cuda.is_available():
        cuda_info = {
            "available": True,
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": f"{torch.cuda.get_device_capability(0)[0]}.{torch.cuda.get_device_capability(0)[1]}",
            "torch_cuda_version": torch.version.cuda,
            "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        }

    driver_version = "unknown"
    try:
        res = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        driver_version = res.split("\n")[0].strip()
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cuda_driver": driver_version,
        "gpu": cuda_info,
        "packages": packages,
    }


def get_checkpoint_info(args: Any) -> Dict[str, Any]:
    """Extracts information about the checkpoints being used."""
    info = {
        "model_version_or_path": getattr(args, "version", "unknown"),
        "vision_pretrained": getattr(args, "vision_pretrained", "unknown"),
        "vision_tower": getattr(args, "vision_tower", "openai/clip-vit-large-patch14"),
    }
    for key, path in [("model_path", getattr(args, "version", None)), ("sam_path", getattr(args, "vision_pretrained", None))]:
        if path and os.path.exists(path):
            if os.path.isfile(path):
                size_mb = os.path.getsize(path) / (1024**2)
                info[f"{key}_size_mb"] = round(size_mb, 2)
            elif os.path.isdir(path):
                total_sz = sum(
                    os.path.getsize(os.path.join(r, f))
                    for r, _, files in os.walk(path)
                    for f in files
                )
                info[f"{key}_size_mb"] = round(total_sz / (1024**2), 2)
    return info


def build_experiment_manifest(
    experiment_id: str,
    args: Any,
    metrics: Optional[Dict[str, Any]] = None,
    resource_usage: Optional[Dict[str, Any]] = None,
    cwd: str = ".",
) -> Dict[str, Any]:
    """Builds a standardized experiment manifest dictionary."""
    args_dict = vars(args) if hasattr(args, "__dict__") else (args if isinstance(args, dict) else {})
    # Filter out non-serializable elements
    safe_args = {k: v for k, v in args_dict.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}

    manifest = {
        "experiment_id": experiment_id,
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "timestamp_unix": time.time(),
        "git": get_git_info(cwd),
        "environment": get_environment_info(),
        "checkpoints": get_checkpoint_info(args),
        "hyperparameters": safe_args,
        "metrics": metrics or {},
        "resource_usage": resource_usage or {},
    }
    return manifest


def save_experiment_manifest(
    manifest: Dict[str, Any],
    output_dir: str,
    registry_file: str = "results/experiments_registry.jsonl",
) -> str:
    """Saves the experiment manifest to JSON and appends a summary to the registry."""
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "experiment_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    os.makedirs(os.path.dirname(registry_file) or ".", exist_ok=True)
    summary_entry = {
        "experiment_id": manifest["experiment_id"],
        "timestamp": manifest["timestamp_iso"],
        "git_commit": manifest["git"]["commit"][:8],
        "git_branch": manifest["git"]["branch"],
        "model": manifest["checkpoints"]["model_version_or_path"],
        "num_frames": manifest["hyperparameters"].get("num_frames"),
        "precision": manifest["hyperparameters"].get("precision"),
        "metrics": manifest["metrics"],
        "peak_vram_mb": manifest["resource_usage"].get("peak_vram_mb"),
        "manifest_path": os.path.abspath(manifest_path),
    }
    with open(registry_file, "a") as f:
        f.write(json.dumps(summary_entry) + "\n")

    return manifest_path
