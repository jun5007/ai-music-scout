from __future__ import annotations

from pathlib import Path

from app.database import (
    DB_PATH,
    SEARCH_DB_PATH,
    catalog_stats,
    explain_search,
    search_songs,
)
from app.main import app


def test_catalog_is_read_only_and_complete() -> None:
    before = DB_PATH.stat().st_mtime_ns
    stats = catalog_stats()
    assert stats["integrity"] == "readable"
    assert stats["total"] == 414_737
    assert stats["conflicts"] == 708
    assert stats["discoverable"] == 414_029
    assert DB_PATH.stat().st_mtime_ns == before
    assert SEARCH_DB_PATH.is_file()


def test_application_routes_are_registered() -> None:
    paths = {route.path for route in app.routes}
    assert {"/", "/api/songs", "/health", "/static"}.issubset(paths)


def test_default_page_uses_real_catalog_rows() -> None:
    result = search_songs()
    assert len(result.songs) == 24
    assert result.has_next is True
    assert all(song["song_id"] for song in result.songs)
    assert all(song["permission_status"] == "unverified" for song in result.songs)
    assert all("audio_url" not in song for song in result.songs)


def test_title_search_and_suno_link() -> None:
    result = search_songs(query="Scarlet Touch")
    assert any(song["title"] == "Scarlet Touch" for song in result.songs)
    target = next(song for song in result.songs if song["title"] == "Scarlet Touch")
    assert target["suno_url"] == f"https://suno.com/song/{target['song_id']}"


def test_genre_and_korean_filters() -> None:
    metal = search_songs(genre="metal").songs
    assert metal
    assert all("metal" in song["raw_tags"].casefold() for song in metal)

    korean = search_songs(korean_only=True).songs
    assert korean
    assert all(song["ko_candidate"] for song in korean)


def test_sorting_and_pagination() -> None:
    page_one = search_songs(sort="play_desc", page=1)
    page_two = search_songs(sort="play_desc", page=2)
    values = [song["play_count_max"] for song in page_one.songs]
    assert values == sorted(values, reverse=True)
    assert page_one.has_next is True
    assert page_two.has_previous is True
    assert {song["song_id"] for song in page_one.songs}.isdisjoint(
        {song["song_id"] for song in page_two.songs}
    )


def test_empty_result_and_genre_query_plan() -> None:
    assert not search_songs(query="no-result-token-9fd3a7c1").songs
    plan = " ".join(explain_search(genre="metal"))
    assert "idx_tag_sort_play_desc" in plan


def test_template_and_static_assets() -> None:
    root = Path(__file__).resolve().parents[1]
    template = (root / "app" / "templates" / "index.html").read_text(encoding="utf-8")
    assert "Suno에서 듣기" in template
    assert "audio_url" not in template
    assert "empty-state" in template
    assert "next-page" in template
    assert (root / "app" / "static" / "styles.css").stat().st_size > 5_000
