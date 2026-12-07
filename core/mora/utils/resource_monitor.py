import os
import shutil
import subprocess
import time
import threading
from typing import Dict, Any, Optional

try:
    import torch
except ImportError:
    torch = None


def get_gpu_status() -> Dict[str, Any]:
    """Queries NVIDIA GPU status using nvidia-smi."""
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in res.stdout.strip().split("\n") if line.strip()]
        gpus = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                gpus.append({
                    "name": parts[0],
                    "total_mb": float(parts[1]),
                    "used_mb": float(parts[2]),
                    "free_mb": float(parts[3]),
                    "utilization_pct": float(parts[4]),
                    "temperature_c": float(parts[5]),
                    "power_w": float(parts[6]),
                })
        return {"available": True, "gpus": gpus, "count": len(gpus)}
    except Exception as e:
        return {"available": False, "error": str(e), "gpus": [], "count": 0}


def get_disk_status(path: str = ".") -> Dict[str, Any]:
    """Queries disk usage for the given path."""
    try:
        usage = shutil.disk_usage(path)
        return {
            "path": os.path.abspath(path),
            "total_gb": round(usage.total / (1024**3), 2),
            "used_gb": round(usage.used / (1024**3), 2),
            "free_gb": round(usage.free / (1024**3), 2),
            "used_pct": round((usage.used / usage.total) * 100, 1),
        }
    except Exception as e:
        return {"error": str(e), "path": path}


def get_gpu_processes() -> list:
    """Lists processes running on NVIDIA GPUs."""
    try:
        cmd = [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in res.stdout.strip().split("\n") if line.strip()]
        procs = []
        for line in lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                procs.append({
                    "pid": int(parts[0]),
                    "name": parts[1],
                    "used_memory_mb": float(parts[2]),
                })
        return procs
    except Exception:
        return []


class ResourceMonitor:
    """Background monitor that samples GPU and disk usage at regular intervals."""

    def __init__(self, interval: float = 1.0, disk_path: str = "."):
        self.interval = interval
        self.disk_path = disk_path
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples = []
        self.peak_gpu_mb = 0.0

    def _sample(self):
        while not self._stop_event.is_set():
            gpu = get_gpu_status()
            disk = get_disk_status(self.disk_path)
            sample_data = {
                "timestamp": time.time(),
                "gpu": gpu,
                "disk": disk,
            }
            if gpu.get("available") and gpu["gpus"]:
                vram_used = gpu["gpus"][0]["used_mb"]
                if vram_used > self.peak_gpu_mb:
                    self.peak_gpu_mb = vram_used
            self.samples.append(sample_data)
            self._stop_event.wait(self.interval)

    def start(self):
        self._stop_event.clear()
        self.samples = []
        self.peak_gpu_mb = 0.0
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        return self.summary()

    def summary(self) -> Dict[str, Any]:
        disk = get_disk_status(self.disk_path)
        gpu = get_gpu_status()
        return {
            "samples_count": len(self.samples),
            "peak_vram_used_mb": self.peak_gpu_mb,
            "current_gpu": gpu,
            "current_disk": disk,
        }


def print_system_snapshot(disk_path: str = "."):
    """Prints a clean CLI overview of GPU and Disk status."""
    gpu = get_gpu_status()
    disk = get_disk_status(disk_path)
    procs = get_gpu_processes()

    print("=" * 60)
    print(" SYSTEM RESOURCE MONITOR SNAPSHOT")
    print("=" * 60)

    if gpu.get("available") and gpu["gpus"]:
        for i, g in enumerate(gpu["gpus"]):
            print(f"GPU {i}: {g['name']}")
            print(f"  VRAM: {g['used_mb']:.1f} MB / {g['total_mb']:.1f} MB ({g['free_mb']:.1f} MB free)")
            print(f"  Utilization: {g['utilization_pct']:.0f}% | Temp: {g['temperature_c']:.0f}°C | Power: {g['power_w']:.1f}W")
    else:
        print("GPU: No NVIDIA GPU detected or nvidia-smi failed.")

    print(f"\nActive GPU Compute Jobs: {len(procs)}")
    if procs:
        for p in procs:
            print(f"  PID {p['pid']}: {p['name']} ({p['used_memory_mb']:.1f} MB)")
    else:
        print("  -> GPUs are completely free (0 active compute jobs).")

    print(f"\nDisk Status ({disk.get('path', disk_path)}):")
    if "error" not in disk:
        print(f"  Total: {disk['total_gb']} GB | Used: {disk['used_gb']} GB ({disk['used_pct']}%) | Free: {disk['free_gb']} GB")
    else:
        print(f"  Disk query failed: {disk.get('error')}")
    print("=" * 60)


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "."
    print_system_snapshot(path)
