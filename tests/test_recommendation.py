from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.main import app
from app.recommendation import (
    Explanation,
    ExplanationBatch,
    RecommendationError,
    RecommendationService,
    TasteProfile,
    normalize_preference_text,
    rerank_candidates,
)


ROOT = Path(__file__).resolve().parents[1]


def _song(song_id: str, title: str, tags: str, creator: str) -> dict:
    return {
        "song_id": song_id,
        "title": title,
        "raw_tags": tags,
        "tags": [item.strip() for item in tags.split(",")],
        "creator_id": creator,
        "creator_name": creator,
    }


def test_taste_schema_rejects_extra_and_non_string_values() -> None:
    profile = TasteProfile.model_validate({
        "preferred_genres": ["jazz"], "preferred_moods": ["잔잔한"],
        "preferred_instruments": ["piano"], "preferred_vocals": [],
        "listening_contexts": ["밤"], "disliked_elements": ["rock"],
        "unknown_information": ["보컬 선호"],
    })
    assert profile.preferred_genres == ["jazz"]
    with pytest.raises(ValidationError):
        TasteProfile.model_validate({**profile.model_dump(), "invented": ["x"]})
    with pytest.raises(ValidationError):
        TasteProfile.model_validate({**profile.model_dump(), "preferred_genres": [3]})


def test_preference_input_is_bounded_and_control_characters_fail() -> None:
    assert normalize_preference_text("  잔잔한   피아노  ") == "잔잔한 피아노"
    with pytest.raises(RecommendationError):
        normalize_preference_text(" ")
    with pytest.raises(RecommendationError):
        normalize_preference_text("정상\u0007입력")


def test_dislike_penalty_and_creator_diversity_are_deterministic() -> None:
    profile = TasteProfile(
        preferred_genres=["ambient"], preferred_moods=["calm"],
        preferred_instruments=["piano"], preferred_vocals=[],
        listening_contexts=[], disliked_elements=["rock"], unknown_information=[],
    )
    candidates = [
        (_song("a", "Calm Rock", "ambient, piano, rock", "same"), .90),
        (_song("b", "Quiet Keys", "ambient, piano, calm", "same"), .84),
        (_song("c", "Night Air", "ambient, calm", "other"), .82),
    ]
    ranked = rerank_candidates(candidates, profile, 3)
    assert ranked[0].song["song_id"] == "b"
    rock = next(item for item in ranked if item.song["song_id"] == "a")
    assert rock.dislike_penalty > 0
    assert len({item.song["song_id"] for item in ranked}) == 3


def test_explanations_must_use_allowed_ids_and_literal_metadata_evidence() -> None:
    ranked = rerank_candidates(
        [(_song("a", "Quiet Keys", "ambient, piano", "creator"), .8)],
        TasteProfile(
            preferred_genres=["ambient"], preferred_moods=[], preferred_instruments=[],
            preferred_vocals=[], listening_contexts=[], disliked_elements=[], unknown_information=[],
        ), 1,
    )
    valid = ExplanationBatch(explanations=[Explanation(
        song_id="a", reason="piano 태그가 요청한 분위기와 관련 있습니다.", evidence_terms=["piano"]
    )])
    assert RecommendationService._validate_explanations(valid, ranked)["a"].evidence_terms == ["piano"]
    invented_id = ExplanationBatch(explanations=[Explanation(
        song_id="invented", reason="ambient 태그를 근거로 연결했습니다.", evidence_terms=["ambient"]
    )])
    with pytest.raises(RecommendationError):
        RecommendationService._validate_explanations(invented_id, ranked)
    invented_evidence = ExplanationBatch(explanations=[Explanation(
        song_id="a", reason="violin 태그가 요청과 관련 있습니다.", evidence_terms=["violin"]
    )])
    with pytest.raises(RecommendationError):
        RecommendationService._validate_explanations(invented_evidence, ranked)


def test_recommendation_routes_and_existing_routes_are_registered() -> None:
    paths = {route.path for route in app.routes}
    assert {"/recommend", "/api/recommendations", "/api/recommendations/status"}.issubset(paths)
    assert {"/", "/api/songs", "/api/semantic-search", "/evaluate", "/player-pilot"}.issubset(paths)
    template = (ROOT / "app" / "templates" / "recommendation.html").read_text(encoding="utf-8")
    assert "나만의 AI 음악 추천" in template
    assert "5,000곡 대상" in template


def test_recommendation_ui_never_embeds_audio_url() -> None:
    template = (ROOT / "app" / "templates" / "recommendation.html").read_text(encoding="utf-8")
    script = (ROOT / "app" / "static" / "recommendation.js").read_text(encoding="utf-8")
    assert "Suno에서 듣기" in script
    assert "audio_url" not in template + script
    assert "/api/recommendations" in script
