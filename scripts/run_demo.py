"""Run the public synthetic demo without downloading data or models."""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from create_demo_fixture import build_demo  # noqa: E402


def main() -> None:
    demo_dir = PROJECT_ROOT / "data" / "demo"
    catalog = demo_dir / "suno_catalog.sqlite"
    search = demo_dir / "suno_search.sqlite"
    if not catalog.exists() or not search.exists():
        build_demo(demo_dir, force=True)
    os.environ.setdefault("AI_MUSIC_SCOUT_DB", str(catalog))
    os.environ.setdefault("AI_MUSIC_SCOUT_SEARCH_DB", str(search))
    os.environ.setdefault("AI_MUSIC_SCOUT_SEMANTIC_DIR", str(demo_dir / "semantic_unavailable"))
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()

