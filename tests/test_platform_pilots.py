import json
import uuid
from pathlib import Path

import pytest

from app.battle import BattleService, BattleValidationError
from app.community import CommunityService, CommunityValidationError
from app.dance import DancePlan, create_plan
from app.main import app
from app.mentors import MentorResult, analyze_song


def fake_songs(ids):
    return {
        song_id: {
            "song_id": song_id,
            "title": "Hopeful Piano Story",
            "creator_name": "Test Creator",
            "tags": ["piano", "story", "pop"],
            "raw_tags": "piano, story, pop",
        }
        for song_id in ids
        if song_id == "song-1"
    }


def test_community_rating_and_shrunk_chart(tmp_path: Path):
    service = CommunityService(tmp_path / "ratings.json", fake_songs)
    rater = str(uuid.uuid4())
    saved = service.save_rating("song-1", rater, 5)
    chart = service.chart()
    assert saved["saved"] is True
    assert chart["entries"][0]["pilot_score"] == pytest.approx(20 / 6, abs=1e-4)
    assert chart["entries"][0]["rating_count"] == 1
    assert service.my_ratings(rater)[0]["score"] == 5


def test_community_rejects_identity_and_unknown_song(tmp_path: Path):
    service = CommunityService(tmp_path / "ratings.json", fake_songs)
    with pytest.raises(CommunityValidationError):
        service.save_rating("song-1", "name@example.com", 5)
    with pytest.raises(CommunityValidationError):
        service.save_rating("missing", str(uuid.uuid4()), 5)


def test_battle_hides_identity_and_rejects_duplicate(tmp_path: Path):
    audio_a = tmp_path / "a.wav"
    audio_b = tmp_path / "b.wav"
    audio_a.write_bytes(b"RIFF")
    audio_b.write_bytes(b"RIFF")
    config = tmp_path / "battle.json"
    config.write_text(json.dumps({
        "battle_id": "pilot",
        "tracks": [
            {"side": "A", "label": "Alpha", "local_path": str(audio_a), "static_url": "/a.wav", "project_owned": True, "actual_ai_music": False},
            {"side": "B", "label": "Beta", "local_path": str(audio_b), "static_url": "/b.wav", "project_owned": True, "actual_ai_music": False},
        ],
    }), encoding="utf-8")
    service = BattleService(config, tmp_path / "votes.json")
    state = service.public_state()
    assert "label" not in state["tracks"][0]
    voter = str(uuid.uuid4())
    result = service.vote("pilot", voter, "A")
    assert result["counts"] == {"A": 1, "B": 0}
    assert result["tracks"][0]["label"] == "Alpha"
    with pytest.raises(BattleValidationError):
        service.vote("pilot", voter, "B")


def test_mentor_schema_and_evidence_are_metadata_grounded():
    song = fake_songs(["song-1"])["song-1"]
    results = analyze_song(song)
    assert len(results) == 2
    parsed = [MentorResult.model_validate(item) for item in results]
    matched = {term for item in parsed for evidence in item.evidence for term in evidence.matched_terms}
    assert matched <= {"story", "hope", "pop"}
    assert all(item.mode == "deterministic_test_fixture" for item in parsed)


@pytest.mark.parametrize("style", ["easy", "kpop", "hiphop"])
def test_dance_plan_has_valid_eight_counts(style):
    plan = DancePlan.model_validate(create_plan(fake_songs(["song-1"])["song-1"], style))
    assert [step.count for step in plan.steps] == list(range(1, 9))
    assert plan.beat_synchronized is False


def test_new_routes_are_registered():
    paths = {route.path for route in app.routes}
    assert {"/charts", "/battle", "/mentors", "/dance", "/my-music"} <= paths
