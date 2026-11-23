from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import app.recommendation as recommendation_module
from app.recommendation import (
    LLMRequestError,
    LLMStructuredOutputError,
    RankedSong,
    RecommendationError,
    RecommendationService,
    TasteProfile,
    build_evidence_plan,
)
from app.semantic_search import SemanticUnavailableError
from app.semantic_search import SemanticHit, SemanticPage


ROOT = Path(__file__).resolve().parents[1]

def profile(*, positives: list[str] | None = None, dislikes: list[str] | None = None) -> TasteProfile:
    return TasteProfile(
        preferred_genres=positives or [],
        preferred_moods=[],
        preferred_instruments=[],
        preferred_vocals=[],
        listening_contexts=[],
        disliked_elements=dislikes or [],
        unknown_information=[],
    )


def ranked_song(
    song_id: str,
    title: str,
    tags: list[str],
    *,
    matched: list[str],
    disliked: list[str] | None = None,
) -> RankedSong:
    return RankedSong(
        song={
            "song_id": song_id,
            "title": title,
            "tags": tags,
            "raw_tags": " , ".join(tags),
            "creator_id": f"creator-{song_id}",
            "creator_name": f"Creator {song_id}",
        },
        semantic_similarity=0.8,
        preference_boost=0.0,
        dislike_penalty=0.0,
        diversity_penalty=0.0,
        final_score=0.8,
        matched_preferences=matched,
        matched_dislikes=disliked or [],
    )


class SequenceLLM:
    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int):
        self.calls.append({"system": system, "user": user, "schema": schema, "max_tokens": max_tokens})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response, 1.0


def draft(song_id: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {"song_id": song_id, "reason": reason, **extra}


def batch(*rows: dict[str, Any]) -> dict[str, Any]:
    return {"explanations": list(rows)}


def test_reported_user_phrase_hallucination_is_rejected_and_falls_back() -> None:
    item = ranked_song("snow", "눈 오는 밤에", ["carol", "R&B"], matched=["밤에"])
    invalid = batch(draft(
        "snow",
        "비 오는 날 밤에 태그가 있어 산책 취향과 잘 맞습니다.",
        evidence_terms=["비 오는 날 밤에", "carol"],
    ))
    service = RecommendationService(llm=SequenceLLM([invalid, invalid]), semantic=object())
    explanations, _ = service._explain(profile(positives=["밤에"]), [item])
    result = explanations["snow"]
    assert result.source == "metadata_fallback"
    assert result.fallback_reason == "no_verified_preference_match"
    assert result.evidence_terms == ["carol", "R&B"]
    assert "비 오는 날 밤에" not in result.reason
    assert service.llm.calls == []


def test_exact_program_selected_title_or_tag_is_accepted() -> None:
    item = ranked_song("star", "별 헤는 밤", ["ballad", "soft", "sentimental"], matched=["soft"])
    valid = batch(draft("star", "soft 태그가 입력한 부드러운 분위기와 문자상 연결됩니다."))
    service = RecommendationService(llm=SequenceLLM([valid]), semantic=object())
    explanations, _ = service._explain(profile(positives=["soft"]), [item])
    result = explanations["star"]
    assert result.source == "qwen"
    assert result.evidence_terms == ["soft"]
    assert result.fallback_reason is None


def test_grounding_comparison_normalizes_case_and_whitespace_without_changing_evidence() -> None:
    item = ranked_song("case", "Night", ["  Soft  "], matched=["soft"])
    valid = batch(draft("case", "SOFT 태그가 입력 취향과 문자상 연결됩니다."))
    explanations, _ = RecommendationService(
        llm=SequenceLLM([valid]), semantic=object()
    )._explain(profile(positives=["soft"]), [item])
    result = explanations["case"]
    assert result.source == "qwen"
    assert result.evidence_terms == ["Soft"]


def test_only_invalid_song_is_retried_while_valid_song_is_preserved() -> None:
    first = ranked_song("a", "눈 오는 밤에", ["carol"], matched=["밤에"])
    second = ranked_song("b", "별 헤는 밤", ["soft"], matched=["soft"])
    initial = batch(draft("b", "비 오는 날 밤에 태그가 요청과 관련 있습니다."))
    retry = batch(draft("b", "soft 태그가 입력한 부드러운 분위기와 문자상 연결됩니다."))
    llm = SequenceLLM([initial, retry])
    explanations, _ = RecommendationService(llm=llm, semantic=object())._explain(
        profile(positives=["밤에", "soft"]), [first, second]
    )
    assert explanations["a"].source == "metadata_fallback"
    assert explanations["a"].fallback_reason == "no_verified_preference_match"
    assert explanations["b"].source == "qwen"
    assert all('"song_id": "a"' not in call["user"] for call in llm.calls)
    assert all('"song_id": "b"' in call["user"] for call in llm.calls)


def test_two_consecutive_invalid_explanations_use_safe_fallback() -> None:
    item = ranked_song("a", "별 헤는 밤", ["soft"], matched=["soft"])
    invalid = batch(draft("a", "사용자 요청과 완벽하게 맞는 최고의 곡입니다."))
    explanations, _ = RecommendationService(
        llm=SequenceLLM([invalid, invalid]), semantic=object()
    )._explain(profile(positives=["soft"]), [item])
    result = explanations["a"]
    assert result.source == "metadata_fallback"
    assert result.evidence_terms == ["soft"]
    assert "최고" not in result.reason


def test_unknown_duplicate_and_missing_song_ids_cannot_change_allowed_results() -> None:
    first = ranked_song("a", "Night A", ["calm"], matched=["calm"])
    second = ranked_song("b", "Night B", ["soft"], matched=["soft"])
    malformed = batch(
        draft("unknown", "calm 태그가 요청과 관련 있습니다."),
        draft("a", "calm 태그가 요청과 관련 있습니다."),
        draft("a", "calm 태그를 중복으로 설명합니다."),
    )
    empty = batch()
    valid_b = batch(draft("b", "soft 태그가 요청한 부드러운 분위기와 관련 있습니다."))
    explanations, _ = RecommendationService(
        llm=SequenceLLM([malformed, empty, valid_b]), semantic=object()
    )._explain(profile(positives=["calm", "soft"]), [first, second])
    assert set(explanations) == {"a", "b"}
    assert explanations["a"].source == "metadata_fallback"
    assert explanations["a"].fallback_detail == "llm_invalid_explanation_count"
    assert explanations["b"].source == "qwen"


def test_missing_metadata_is_disclosed_without_inventing_evidence() -> None:
    item = ranked_song("empty", "", [], matched=[])
    llm = SequenceLLM([])
    explanations, _ = RecommendationService(llm=llm, semantic=object())._explain(
        profile(positives=["ambient"]), [item]
    )
    result = explanations["empty"]
    assert result.source == "metadata_fallback"
    assert result.grounding_status == "metadata_missing"
    assert result.evidence_terms == []
    assert "메타데이터가 부족" in result.reason
    assert llm.calls == []


def test_disliked_term_is_not_selected_or_accepted_as_positive_reason() -> None:
    item = ranked_song("mixed", "Calm Night", ["calm", "rock"], matched=["calm"], disliked=["rock"])
    plan = build_evidence_plan(item, profile(positives=["calm"], dislikes=["rock"]))
    assert plan.evidence_terms == ["calm"]
    assert plan.evidence_items[0].source_type == "tag"
    invalid = batch(draft("mixed", "calm과 rock 태그가 요청 취향에 잘 맞습니다."))
    explanations, _ = RecommendationService(
        llm=SequenceLLM([invalid, invalid]), semantic=object()
    )._explain(profile(positives=["calm"], dislikes=["rock"]), [item])
    result = explanations["mixed"]
    assert result.source == "metadata_fallback"
    assert "rock" not in " ".join(result.evidence_terms).casefold()
    assert "rock" not in result.reason.casefold()


def test_repeated_invalid_json_uses_fallback_but_transport_failure_is_not_hidden() -> None:
    item = ranked_song("a", "Night", ["calm"], matched=["calm"])
    structured = LLMStructuredOutputError("invalid json")
    explanations, _ = RecommendationService(
        llm=SequenceLLM([structured, structured]), semantic=object()
    )._explain(profile(positives=["calm"]), [item])
    assert explanations["a"].source == "metadata_fallback"
    with pytest.raises(LLMRequestError):
        RecommendationService(
            llm=SequenceLLM([LLMRequestError("connection failed")]), semantic=object()
        )._explain(profile(positives=["calm"]), [item])


def test_transport_failure_after_partial_invalid_output_is_not_hidden() -> None:
    item = ranked_song("a", "Night", ["calm"], matched=["calm"])
    invalid = batch(draft("a", "근거가 없는 설명입니다."))
    with pytest.raises(LLMRequestError):
        RecommendationService(
            llm=SequenceLLM([invalid, LLMRequestError("connection failed")]), semantic=object()
        )._explain(profile(positives=["calm"]), [item])


def test_e5_failure_is_not_converted_to_success(monkeypatch: pytest.MonkeyPatch) -> None:
    class TasteOnlyLLM:
        def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int):
            del system, user, schema, max_tokens
            return profile(positives=["ambient"]).model_dump(), 1.0

    class BrokenSemantic:
        def search(self, query: str, page: int, page_size: int):
            del query, page, page_size
            raise SemanticUnavailableError("E5 unavailable")

    monkeypatch.setattr(recommendation_module, "songs_by_ids", lambda ids: {})
    with pytest.raises(RecommendationError, match="E5 unavailable"):
        RecommendationService(llm=TasteOnlyLLM(), semantic=BrokenSemantic()).recommend("ambient 음악")


def test_missing_catalog_id_is_a_data_integrity_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class TasteOnlyLLM:
        def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int):
            del system, user, schema, max_tokens
            return profile(positives=["ambient"]).model_dump(), 1.0

    class OneHitSemantic:
        def search(self, query: str, page: int, page_size: int):
            del page, page_size
            return SemanticPage(
                hits=[SemanticHit(song_id="missing", similarity=0.8, rank=1)],
                query=query, page=1, page_size=48, has_previous=False, has_next=False,
                initialization_ms=0.0, search_ms=1.0, total_ms=1.0, from_cache=False,
            )

    monkeypatch.setattr(recommendation_module, "songs_by_ids", lambda ids: {})
    with pytest.raises(RecommendationError, match="곡 ID 연결"):
        RecommendationService(llm=TasteOnlyLLM(), semantic=OneHitSemantic()).recommend("ambient 음악")


def test_ui_labels_qwen_and_metadata_fallback_separately() -> None:
    script = (ROOT / "app" / "static" / "recommendation.js").read_text(encoding="utf-8")
    assert "메타데이터 안전 설명" in script
    assert "recommendation_reason_source" in script
    assert "프로그램 검증 근거" in script
