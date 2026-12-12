from __future__ import annotations

from typing import Any

from app.recommendation import RankedSong, RecommendationService, TasteProfile


class TasteLLM:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.raw = raw
        self.system = ""

    def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int):
        del user, schema, max_tokens
        self.system = system
        return self.raw, 1.0


class ReasonLLM:
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int):
        del system, user, schema, max_tokens
        return {"explanations": [{"song_id": "song", "reason": self.reason}]}, 1.0


def raw_profile(**updates: Any) -> dict[str, list[str]]:
    result = {
        "preferred_genres": [],
        "preferred_moods": ["잔잔한", "몽환적인"],
        "preferred_instruments": [],
        "preferred_vocals": [],
        "listening_contexts": [],
        "disliked_elements": ["시끄러운", "록"],
        "unknown_information": [],
    }
    result.update(updates)
    return result


def ranked(title: str, tags: list[str], matched: list[str]) -> RankedSong:
    return RankedSong(
        song={
            "song_id": "song", "title": title, "tags": tags,
            "raw_tags": ", ".join(tags), "creator_id": "creator", "creator_name": "Creator",
        },
        semantic_similarity=0.8, preference_boost=0.0, dislike_penalty=0.0,
        diversity_penalty=0.0, final_score=0.8,
        matched_preferences=matched, matched_dislikes=[],
    )


def explanation_profile() -> TasteProfile:
    return TasteProfile(
        preferred_genres=[], preferred_moods=["soft"], preferred_instruments=[],
        preferred_vocals=[], listening_contexts=[], disliked_elements=[], unknown_information=[],
    )


def test_rainy_night_and_solo_walk_are_moved_to_listening_contexts() -> None:
    llm = TasteLLM(raw_profile(
        preferred_instruments=["비 오는 날 밤에"],
        preferred_vocals=["혼자 산책하면서"],
    ))
    service = RecommendationService(llm=llm, semantic=object())
    profile, _ = service.analyze_taste(
        "비 오는 날 밤에 혼자 산책하면서 듣기 좋은 잔잔하고 몽환적인 음악을 추천해 줘. 시끄러운 록 음악은 싫어."
    )
    assert profile.preferred_instruments == []
    assert profile.preferred_vocals == []
    assert profile.listening_contexts == ["비 오는 날 밤에", "혼자 산책하면서"]
    assert {"선호 악기 미언급", "선호 보컬 미언급"} <= set(profile.unknown_information)


def test_unmentioned_instrument_and_vocal_are_removed_instead_of_invented() -> None:
    llm = TasteLLM(raw_profile(
        preferred_instruments=["피아노"],
        preferred_vocals=["여성 보컬"],
        listening_contexts=["밤 산책"],
    ))
    profile, _ = RecommendationService(llm=llm, semantic=object()).analyze_taste(
        "밤 산책에 어울리는 잔잔한 음악이 좋아."
    )
    assert profile.preferred_instruments == []
    assert profile.preferred_vocals == []
    assert profile.listening_contexts == ["밤 산책"]


def test_explicit_instrument_and_vocal_remain_in_correct_categories() -> None:
    llm = TasteLLM(raw_profile(
        preferred_instruments=["피아노"],
        preferred_vocals=["여성 보컬"],
        listening_contexts=["밤 산책"],
    ))
    service = RecommendationService(llm=llm, semantic=object())
    profile, _ = service.analyze_taste("밤 산책에 피아노와 여성 보컬이 있는 잔잔한 음악을 듣고 싶어.")
    assert profile.preferred_instruments == ["피아노"]
    assert profile.preferred_vocals == ["여성 보컬"]
    assert profile.listening_contexts == ["밤 산책"]
    query = service._retrieval_query(profile, "원문")
    assert "피아노" in query and "여성 보컬" in query and "밤 산책" in query


def test_taste_prompt_defines_categories_and_negative_examples() -> None:
    llm = TasteLLM(raw_profile())
    RecommendationService(llm=llm, semantic=object()).analyze_taste("잔잔하고 몽환적인 음악이 좋아.")
    assert "시간·날씨·장소·활동·동행 상황" in llm.system
    assert "악기나 보컬이 아니다" in llm.system
    assert "언급되지 않은 악기·보컬·장르는 빈 배열" in llm.system


def test_broken_json_fragment_reason_is_rejected() -> None:
    service = RecommendationService(llm=ReasonLLM("눈 오는 밤에'}, {"), semantic=object())
    explanations, _ = service._explain(explanation_profile(), [ranked("눈 오는 밤에", ["soft"], ["soft"])])
    assert explanations["song"].source == "metadata_fallback"
    assert explanations["song"].fallback_reason == "llm_grounding_validation_failed"


def test_title_only_reason_is_rejected() -> None:
    service = RecommendationService(llm=ReasonLLM("단풍 비오는 날의 오후 눈"), semantic=object())
    item = ranked("단풍 비오는 날의 오후 눈", ["soft"], ["비오는"])
    profile = TasteProfile(
        preferred_genres=[], preferred_moods=["비오는"], preferred_instruments=[],
        preferred_vocals=[], listening_contexts=[], disliked_elements=[], unknown_information=[],
    )
    explanations, _ = service._explain(profile, [item])
    assert explanations["song"].source == "metadata_fallback"


def test_short_complete_korean_reason_with_real_evidence_is_accepted() -> None:
    reason = "soft 태그가 요청한 차분한 분위기와 연결됩니다."
    explanations, _ = RecommendationService(
        llm=ReasonLLM(reason), semantic=object()
    )._explain(explanation_profile(), [ranked("별 헤는 밤", ["soft"], ["soft"])])
    result = explanations["song"]
    assert result.source == "qwen"
    assert result.reason == reason
    assert result.evidence_terms == ["soft"]


def test_quality_failure_uses_per_song_fallback_without_changing_rank() -> None:
    item = ranked("별 헤는 밤", ["soft"], ["soft"])
    explanations, _ = RecommendationService(
        llm=ReasonLLM("별 헤는 밤"), semantic=object()
    )._explain(explanation_profile(), [item])
    assert list(explanations) == ["song"]
    assert explanations["song"].source == "metadata_fallback"
