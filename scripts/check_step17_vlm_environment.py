"""Read-only GPU/VLM preflight for the shared Ubuntu server."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def module_version(name: str):
    if importlib.util.find_spec(name) is None:
        return None
    module = __import__(name)
    return getattr(module, "__version__", "installed")


def main() -> int:
    root = Path(os.environ.get("AI_MUSIC_SCOUT_ROOT", Path(__file__).resolve().parents[1])).resolve()
    report = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "project_root": str(root),
        "project_root_exists": root.is_dir(),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "packages": {name: module_version(name) for name in ("torch", "torchvision", "transformers", "accelerate", "qwen_vl_utils")},
        "model_path": os.environ.get("AI_MUSIC_SCOUT_VLM_MODEL_PATH"),
        "model_path_exists": Path(os.environ["AI_MUSIC_SCOUT_VLM_MODEL_PATH"]).is_dir() if os.environ.get("AI_MUSIC_SCOUT_VLM_MODEL_PATH") else False,
    }
    nvidia_smi = shutil.which("nvidia-smi")
    report["nvidia_smi"] = nvidia_smi
    if nvidia_smi:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        report["gpu"] = result.stdout.strip()
        report["nvidia_smi_exit_code"] = result.returncode
    try:
        import torch
        report["cuda_available"] = torch.cuda.is_available()
        report["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            report["cuda_device_count"] = torch.cuda.device_count()
            report["cuda_device_0"] = torch.cuda.get_device_name(0)
    except ImportError:
        report["cuda_available"] = False
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
