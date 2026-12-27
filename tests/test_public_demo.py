from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

from scripts.create_demo_fixture import build_demo


def test_synthetic_demo_catalog_and_web_smoke(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    demo_dir = project_root / "data" / f"test-demo-{uuid4().hex}"
    catalog, search = build_demo(demo_dir)
    monkeypatch.setenv("AI_MUSIC_SCOUT_DB", str(catalog))
    monkeypatch.setenv("AI_MUSIC_SCOUT_SEARCH_DB", str(search))
    monkeypatch.setenv("AI_MUSIC_SCOUT_SEMANTIC_DIR", str(demo_dir / "semantic-unavailable"))

    for name in list(sys.modules):
        if name == "app" or name.startswith("app."):
            del sys.modules[name]
    main = importlib.import_module("app.main")
    database = importlib.import_module("app.database")

    try:
        stats = database.catalog_stats()
        assert stats == {
            "total": 60,
            "discoverable": 60,
            "korean": 12,
            "conflicts": 0,
            "integrity": "readable",
        }
        result = database.search_songs(query="piano")
        assert result.songs
        assert all(song["permission_status"] == "synthetic_demo" for song in result.songs)

        with TestClient(main.app) as client:
            assert client.get("/health").status_code == 200
            page = client.get("/")
            assert page.status_code == 200
            assert "AI Music Scout" in page.text
            # 60곡 데모가 원본 카탈로그 규모를 표시하면 안 된다.
            assert "전체 60곡" in page.text
            assert "414,029" not in page.text
            assert "이 실행 환경에는 표본 없음" in page.text
    finally:
        shutil.rmtree(demo_dir, ignore_errors=True)

