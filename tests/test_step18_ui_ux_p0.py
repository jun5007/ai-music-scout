from __future__ import annotations

import re
from pathlib import Path

from app.database import search_songs


ROOT = Path(__file__).resolve().parents[1]


def test_broad_keyword_search_uses_exact_popularity_scan() -> None:
    result = search_songs(query="piano")
    assert result.strategy == "fts_popularity_scan"
    assert len(result.songs) == 24
    order = [
        (song["play_count_max"], song["upvote_count_max"], song["song_id"])
        for song in result.songs
    ]
    assert order == sorted(order, key=lambda row: (-row[0], -row[1], row[2]))
    assert result.connect_ms >= 0
    assert result.query_ms >= 0
    assert result.format_ms >= 0


def test_keyword_api_and_page_expose_measured_states() -> None:
    main_source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    index = (ROOT / "app" / "templates" / "index.html").read_text(encoding="utf-8")
    assert '"timing_ms"' in main_source and '"strategy"' in main_source
    assert 'response.headers["Server-Timing"]' in main_source
    assert "except (RuntimeError, sqlite3.Error)" in main_source
    assert "search-failure" in index


def test_mobile_overflow_fix_targets_causes_not_body_clipping() -> None:
    css = (ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")
    body_rule = re.search(r"body\s*\{(?P<body>.*?)\}", css, re.DOTALL)
    assert body_rule is not None
    assert "overflow-x" not in body_rule.group("body")
    assert ".cover {" in css and "contain: paint" in css
    assert ".site-navigation { min-width: 0" in css
    assert "min-width: 0" in body_rule.group("body")
    assert "width: min(520px, 100%)" in css
    assert "width: min(460px, 100%)" in css


def test_search_and_recommendation_states_are_explicit() -> None:
    index = (ROOT / "app" / "templates" / "index.html").read_text(encoding="utf-8")
    search_js = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
    recommend = (ROOT / "app" / "templates" / "recommendation.html").read_text(
        encoding="utf-8"
    )
    recommend_js = (ROOT / "app" / "static" / "recommendation.js").read_text(
        encoding="utf-8"
    )

    assert all(label in index for label in ("검색 완료", "검색 결과 없음", "검색 실패"))
    assert "searchSubmitting" in search_js and 'textContent = "검색 중"' in search_js
    assert "일반 검색으로 이동" in recommend
    assert "AI 의미 검색으로 이동" in recommend
    for state in ("model-unavailable", "idle", "analyzing", "complete", "error"):
        assert state in recommend_js
    assert "Mock" not in recommend + recommend_js
