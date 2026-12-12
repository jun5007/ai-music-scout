"""Cross-platform offline size/SHA-256 verification for one approved model file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=root / "data/models/qwen3-4b/model_manifest.json")
    parser.add_argument("--model", type=Path, default=root / "data/models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    actual = {"size": args.model.stat().st_size, "sha256": sha256(args.model)}
    ok = actual["size"] == manifest["size"] and actual["sha256"] == manifest["sha256"]
    print(json.dumps({"ok": ok, "model": str(args.model), **actual}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
