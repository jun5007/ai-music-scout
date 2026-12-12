"""Ubuntu preflight: observes GPU/runtime state and never installs or changes anything."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys


def main() -> int:
    report = {"platform": platform.platform(), "python": sys.version, "nvidia_smi": shutil.which("nvidia-smi")}
    if report["nvidia_smi"]:
        result = subprocess.run(
            [report["nvidia_smi"], "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        report["gpu"] = result.stdout.strip()
        report["nvidia_smi_exit_code"] = result.returncode
    else:
        report["gpu"] = "not detected"
    try:
        import torch
        report["torch"] = torch.__version__
        report["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        report["torch"] = "not installed"
        report["cuda_available"] = False
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
