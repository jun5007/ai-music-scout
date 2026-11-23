from __future__ import annotations

from typing import Any

import pytest

from app.recommendation import (
    EvidenceItem,
    EvidencePlan,
    ReasonDraft,
    ReasonValidationError,
    RecommendationService,
    TasteProfile,
    build_evidence_plan,
    rerank_candidates,
    validate_taste_profile,
)


def raw_profile(**updates: Any) -> TasteProfile:
    values: dict[str, list[str]] = {
        "preferred_genres": [], "preferred_moods": [], "preferred_instruments": [],
        "preferred_vocals": [], "listening_contexts": [], "excluded_genres": [],
        "excluded_moods": [], "excluded_vocals": [], "excluded_lyrics": [],
        "optional_conditions": [], "disliked_elements": [], "unknown_information": [],
    }
    values.update(updates)
    return TasteProfile(**values)


def validated(query: str, **raw: Any) -> tuple[TasteProfile, dict[str, Any]]:
    profile = raw_profile(**raw)
    return validate_taste_profile(profile, query, profile.model_dump())


def test_female_vocal_dislike_is_separate_from_calm_jazz_preferences() -> None:
    profile, diagnostics = validated(
        "여성 보컬은 싫고 잔잔한 재즈 음악을 듣고 싶어.",
        preferred_vocals=["여성 보컬"],
        disliked_elements=["여성 보컬"],
    )
    assert profile.preferred_genres == ["재즈"]
    assert profile.preferred_moods == ["잔잔한"]
    assert profile.preferred_vocals == []
    assert profile.excluded_vocals == ["여성 보컬"]
    assert "여성 보컬" in profile.disliked_elements
    assert any(change.startswith("removed_positive_conflict") for change in diagnostics["changes"])


def test_negative_scope_does_not_turn_calm_into_a_preference() -> None:
    profile, _ = validated(
        "잔잔한 음악은 싫고 드럼이 강한 빠른 록 음악이 좋아.",
        preferred_moods=["잔잔한"],
        preferred_genres=["록"],
    )
    assert profile.preferred_genres == ["록"]
    assert profile.preferred_moods == ["빠른"]
    assert profile.preferred_instruments == ["드럼"]
    assert profile.excluded_moods == ["잔잔한"]


def test_optional_lyric_absence_does_not_exclude_humming_or_vocals() -> None:
    profile, _ = validated(
        "가사는 없어도 되지만 여성 보컬의 허밍은 좋아.",
        excluded_lyrics=["가사"], excluded_vocals=["보컬"],
    )
    assert profile.excluded_lyrics == []
    assert profile.excluded_vocals == []
    assert profile.preferred_vocals == ["여성 보컬", "허밍"]
    assert "가사 없음 허용" in profile.optional_conditions


def test_instrumental_request_records_vocal_exclusion_and_study_context() -> None:
    profile, _ = validated(
        "공부할 때 듣기 좋은 잔잔한 피아노 연주곡을 추천해 줘. 보컬이 없는 음악이면 좋겠어."
    )
    assert profile.preferred_moods == ["잔잔한"]
    assert profile.preferred_instruments == ["피아노"]
    assert profile.listening_contexts == ["공부할 때"]
    assert profile.excluded_vocals == ["보컬"]
    assert profile.excluded_lyrics == []


def test_no_lyrics_is_distinct_from_no_vocals() -> None:
    profile, _ = validated("가사가 없는 조용한 음악을 추천해 줘.")
    assert profile.preferred_moods == ["조용한"]
    assert profile.excluded_lyrics == ["가사"]
    assert profile.excluded_vocals == []


def test_no_human_voice_is_distinct_from_no_lyrics() -> None:
    profile, _ = validated("피아노 음악이 좋은데 사람 목소리는 들어가지 않았으면 해.")
    assert profile.preferred_instruments == ["피아노"]
    assert profile.excluded_vocals == ["사람 목소리"]
    assert profile.excluded_lyrics == []


def test_female_vocal_exclusion_does_not_exclude_allowed_male_vocal() -> None:
    profile, _ = validated(
        "여성 보컬이 없는 밝은 팝을 추천해 줘. 남성 보컬은 괜찮아.",
        preferred_vocals=["여성 보컬"],
    )
    assert profile.preferred_genres == ["팝"]
    assert profile.preferred_moods == ["밝은"]
    assert profile.preferred_vocals == []
    assert profile.excluded_vocals == ["여성 보컬"]
    assert "남성 보컬 허용" in profile.optional_conditions


def test_allowed_vocals_and_excluded_explicit_lyrics_remain_separate() -> None:
    profile, _ = validated(
        "보컬은 있어도 괜찮지만 욕설이 들어간 가사는 제외해 줘.",
        excluded_vocals=["보컬"],
    )
    assert profile.excluded_vocals == []
    assert set(profile.excluded_lyrics) == {"욕설", "가사"}
    assert "보컬 허용" in profile.optional_conditions


def candidate(song_id: str, tags: str, similarity: float) -> tuple[dict[str, Any], float]:
    return ({
        "song_id": song_id, "title": song_id, "tags": [tags], "raw_tags": tags,
        "creator_id": f"creator-{song_id}", "creator_name": "Creator",
    }, similarity)


def test_hard_vocal_conflict_is_filtered_but_missing_tag_is_not_proof_of_instrumental() -> None:
    profile, _ = validated(
        "잔잔한 피아노 음악이 좋아. 보컬이 없는 음악이면 좋겠어."
    )
    ranked = rerank_candidates([
        candidate("female", "soft piano female singer", 0.95),
        candidate("unknown", "soft piano", 0.90),
    ], profile, 5)
    assert [item.song["song_id"] for item in ranked] == ["unknown"]
    assert profile.excluded_vocals == ["보컬"]


def test_soft_instrument_instruction_is_not_promoted_as_overall_calm_mood() -> None:
    profile, _ = validated("잔잔한 음악을 듣고 싶어.")
    ranked = rerank_candidates([
        candidate("trumpet", "START WITH SOFT TRUMPET, synthwave", 0.9),
        candidate("calm", "a calm atmosphere", 0.89),
    ], profile, 5)
    by_id = {item.song["song_id"]: item for item in ranked}
    assert by_id["trumpet"].preference_boost == 0.0
    assert by_id["calm"].preference_boost == 0.025


def test_explicit_slow_conflict_is_not_returned_for_fast_rock() -> None:
    profile, _ = validated(
        "운동할 때 신나는 빠른 록 음악이 좋아. 느린 곡은 싫어."
    )
    ranked = rerank_candidates([
        candidate("slow", "melancholic post-punk slow", 0.96),
        candidate("rock", "energetic fast rock guitar", 0.90),
    ], profile, 5)
    assert [item.song["song_id"] for item in ranked] == ["rock"]


def mapped_plan() -> EvidencePlan:
    evidence = EvidenceItem(
        term="soft", source_type="tag", matched_preference="잔잔한",
        match_basis="verified_mapping",
    )
    return EvidencePlan(
        song_id="song", evidence_terms=["soft"], evidence_items=[evidence],
        matched_preferences=["잔잔한"], grounding_status="preference_match",
    )


def test_fallback_reason_is_natural_and_has_no_internal_mapping_term() -> None:
    explanation = RecommendationService._fallback_explanation(
        mapped_plan(), "llm_grounding_validation_failed", "llm_internal_term_exposed"
    )
    assert "soft" in explanation.reason and "잔잔한" in explanation.reason
    assert "명시적 태그 매핑" not in explanation.reason
    assert "프로젝트" not in explanation.reason
    assert "태그은" not in explanation.reason


@pytest.mark.parametrize("reason", [
    "soft 태그는 명시적 태그 매핑에서 요청한 잔잔한 조건과 연결됩니다.",
    "soft 태그는 요청한 잔잔한 및몽환적인 조건과 관련 있습니다.",
])
def test_internal_or_unnatural_qwen_wording_is_rejected(reason: str) -> None:
    with pytest.raises(ReasonValidationError):
        RecommendationService._validate_reason_draft(
            ReasonDraft(song_id="song", reason=reason), mapped_plan(),
            raw_profile(preferred_moods=["잔잔한"]),
        )


def test_evidence_plan_keeps_step25_89_source_typing() -> None:
    profile, _ = validated("잔잔한 음악을 듣고 싶어.")
    ranked = rerank_candidates([candidate("soft", "ballad soft sentimental", 0.8)], profile, 5)
    plan = build_evidence_plan(ranked[0], profile)
    assert plan.evidence_items[0].source_type == "tag"
    assert plan.evidence_items[0].match_basis == "verified_mapping"

