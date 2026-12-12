from __future__ import annotations

from pathlib import Path

import pytest

from app.recommendation import (
    EvidenceItem,
    EvidencePlan,
    RankedSong,
    ReasonDraft,
    ReasonValidationError,
    RecommendationService,
    TasteProfile,
    build_evidence_plan,
    rerank_candidates,
)


def taste() -> TasteProfile:
    return TasteProfile(
        preferred_genres=[],
        preferred_moods=["잔잔한", "몽환적인"],
        preferred_instruments=[],
        preferred_vocals=[],
        listening_contexts=["비 오는 날 밤"],
        disliked_elements=["록"],
        unknown_information=[],
    )


def song(song_id: str, title: str, raw_tags: str, similarity: float) -> tuple[dict, float]:
    return ({
        "song_id": song_id,
        "title": title,
        "tags": [raw_tags],
        "raw_tags": raw_tags,
        "creator_id": f"creator-{song_id}",
        "creator_name": "Creator",
    }, similarity)


def test_korean_substring_in_title_is_not_a_preference_match() -> None:
    ranked = rerank_candidates([song("snow", "눈 오는 밤에", "carol, R&B", 0.8)], taste(), 5)
    item = ranked[0]
    plan = build_evidence_plan(item, taste())
    assert item.matched_preferences == []
    assert item.preference_boost == 0.0
    assert plan.grounding_status == "metadata_only"
    assert all(detail.source_type == "tag" for detail in plan.evidence_items)
    assert "오는" not in plan.matched_preferences


def test_verified_korean_to_english_tag_mapping_is_explicit_and_typed() -> None:
    ranked = rerank_candidates([
        song("ethereal", "별빛", "piano ballad ethereal", 0.79),
        song("soft", "고요한 노래", "ballad soft sentimental", 0.78),
    ], taste(), 5)
    plans = {item.song["song_id"]: build_evidence_plan(item, taste()) for item in ranked}
    ethereal = plans["ethereal"]
    soft = plans["soft"]
    assert ethereal.evidence_terms == ["ethereal"]
    assert ethereal.evidence_items[0] == EvidenceItem(
        term="ethereal", source_type="tag", matched_preference="몽환적인",
        match_basis="verified_mapping",
    )
    assert soft.evidence_terms == ["soft"]
    assert soft.evidence_items[0].matched_preference == "잔잔한"
    assert soft.evidence_items[0].source_type == "tag"


def test_verified_tag_match_can_change_only_deterministic_rerank_order() -> None:
    ranked = rerank_candidates([
        song("snow", "눈 오는 밤에", "carol, R&B", 0.80),
        song("ethereal", "별빛", "piano ballad ethereal", 0.79),
    ], taste(), 5)
    assert [item.song["song_id"] for item in ranked] == ["ethereal", "snow"]
    assert ranked[0].preference_boost == 0.025
    assert ranked[1].preference_boost == 0.0


def mapped_plan() -> EvidencePlan:
    evidence = EvidenceItem(
        term="ethereal", source_type="tag", matched_preference="몽환적인",
        match_basis="verified_mapping",
    )
    return EvidencePlan(
        song_id="song", evidence_terms=["ethereal"], evidence_items=[evidence],
        matched_preferences=["몽환적인"], grounding_status="preference_match",
    )


def test_normal_grounded_mapping_sentence_is_accepted() -> None:
    explanation = RecommendationService._validate_reason_draft(
        ReasonDraft(
            song_id="song",
            reason="ethereal 태그는 요청한 몽환적인 분위기와 관련 있습니다.",
        ),
        mapped_plan(),
        taste(),
    )
    assert explanation.source == "qwen"
    assert explanation.evidence_details[0]["source_type"] == "tag"
    assert explanation.evidence_details[0]["match_basis"] == "verified_mapping"


def test_title_cannot_be_described_as_a_tag() -> None:
    title = EvidenceItem(
        term="눈 오는 밤에", source_type="title", matched_preference="비 오는 날 밤",
        match_basis="exact_tag",
    )
    plan = EvidencePlan(
        song_id="song", evidence_terms=[title.term], evidence_items=[title],
        matched_preferences=["비 오는 날 밤"], grounding_status="preference_match",
    )
    with pytest.raises(ReasonValidationError) as exc_info:
        RecommendationService._validate_reason_draft(
            ReasonDraft(
                song_id="song",
                reason="눈 오는 밤에 태그가 요청한 비 오는 날 밤 상황과 관련 있습니다.",
            ),
            plan,
            taste(),
        )
    assert exc_info.value.code == "wrong_evidence_source"


def test_internal_evidence_variable_name_is_rejected() -> None:
    with pytest.raises(ReasonValidationError) as exc_info:
        RecommendationService._validate_reason_draft(
            ReasonDraft(
                song_id="song",
                reason="ethereal 태그는 program_evidence_terms에서 몽환적인 표현과 연결됩니다.",
            ),
            mapped_plan(),
            taste(),
        )
    assert exc_info.value.code == "internal_term_exposed"


def test_frontend_preserves_legacy_terms_and_displays_evidence_source() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (root / "app" / "static" / "recommendation.js").read_text(encoding="utf-8")
    assert "song.evidence_details" in script
    assert "song.evidence_terms" in script
    assert 'item.source_type === "title" ? "제목" : "태그"' in script

