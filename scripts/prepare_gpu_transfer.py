"""Read-only transfer inventory. It intentionally has no upload or SSH feature."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Print a future transfer inventory only")
    parser.add_argument("--dry-run", action="store_true", required=True)
    args = parser.parse_args()
    includes = [line.strip() for line in (root / "config/transfer_include.txt").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    items, missing = [], []
    for relative in includes:
        path = root / relative
        if not path.exists():
            missing.append(relative)
            continue
        size = path.stat().st_size if path.is_file() else sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        items.append({"path": relative, "type": "file" if path.is_file() else "directory", "bytes": size})
    print(json.dumps({"mode": "DRY_RUN_ONLY", "items": items, "missing": missing, "total_bytes": sum(i["bytes"] for i in items)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
