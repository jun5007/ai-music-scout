from pathlib import Path

import pytest
from fastapi import HTTPException

from app.main import api_song_selection_detail, api_song_selection_search


ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "app" / "templates"
STATIC = ROOT / "app" / "static"


def test_picker_search_reuses_catalog_with_a_small_safe_result() -> None:
    body = api_song_selection_search(q="piano", limit=5)
    assert 0 < len(body["songs"]) <= 5
    assert body["query"] == "piano"
    assert body["elapsed_ms"] >= 0
    assert set(body["songs"][0]) == {
        "song_id", "title", "creator_name", "creator_handle", "tags",
        "play_range", "upvote_range", "ko_candidate",
    }
    assert "audio_url" not in body["songs"][0]
    assert "suno_url" not in body["songs"][0]


def test_picker_detail_validates_uuid_and_catalog_membership() -> None:
    song = api_song_selection_search(q="piano", limit=1)["songs"][0]
    assert api_song_selection_detail(song["song_id"])["song"]["song_id"] == song["song_id"]
    with pytest.raises(HTTPException) as invalid:
        api_song_selection_detail("not-a-song-id")
    assert invalid.value.status_code == 400
    with pytest.raises(HTTPException) as missing:
        api_song_selection_detail("00000000-0000-0000-0000-000000000000")
    assert missing.value.status_code == 404


def test_chart_mentor_and_dance_share_the_same_picker() -> None:
    for name in ("charts.html", "mentors.html", "dance.html"):
        source = (TEMPLATES / name).read_text(encoding="utf-8")
        assert "{% include '_song_picker.html' %}" in source, name
        assert "data-requires-song" in source, name
        assert 'type="text" name="song_id"' not in source, name
    picker = (TEMPLATES / "_song_picker.html").read_text(encoding="utf-8")
    assert 'type="hidden" name="song_id"' in picker
    assert 'role="listbox"' in picker
    assert 'aria-live="polite"' in picker


def test_picker_has_loading_empty_error_selection_and_url_state() -> None:
    script = (STATIC / "song_picker.js").read_text(encoding="utf-8")
    assert "음악을 검색하고 있어요" in script
    assert "검색 결과가 없습니다" in script
    assert "검색 중 오류가 발생했습니다" in script
    assert "history.replaceState" in script
    assert 'event.key === "Enter"' in script
    assert "encodeURIComponent(song.song_id)" in script


def test_search_and_real_recommendation_results_link_to_song_tools() -> None:
    search = (TEMPLATES / "index.html").read_text(encoding="utf-8")
    recommendation = (STATIC / "recommendation.js").read_text(encoding="utf-8")
    for destination in ("charts", "mentors", "dance"):
        assert f'/{destination}?song_id=' in search
    assert "/mentors?song_id=${songId}" in recommendation
    assert "/dance?song_id=${songId}" in recommendation
    assert "renderSongs(payload.songs)" in recommendation


def test_blind_battle_does_not_reveal_or_select_catalog_identity() -> None:
    battle = (TEMPLATES / "battle.html").read_text(encoding="utf-8")
    assert "_song_picker.html" not in battle
    assert "song_id" not in battle


def test_dance_keeps_model_state_and_unsynchronised_contract() -> None:
    dance = (TEMPLATES / "dance.html").read_text(encoding="utf-8")
    dance_logic = (ROOT / "app" / "dance.py").read_text(encoding="utf-8")
    assert "실제 VLM은 실행되지 않았습니다" in dance
    assert "Mock VLM 테스트" in dance
    assert "beat_synchronized: bool = False" in dance_logic
