from __future__ import annotations

from typing import Any

import pytest

from app.recommendation import (
    LLMRequestError,
    LLMStructuredOutputError,
    LocalLlamaServerClient,
    RankedSong,
    RecommendationService,
    TasteProfile,
)


class ResponseClient(LocalLlamaServerClient):
    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        super().__init__(base_url="http://127.0.0.1:18080")
        self.responses = list(responses)
        self.payloads: list[dict[str, Any]] = []

    def _request(self, path, payload=None, *, timeout=None):
        del timeout
        assert path == "/chat/completions"
        self.payloads.append(payload)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def chat_response(content: str, *, finish_reason: str = "stop") -> dict[str, Any]:
    return {
        "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
        "usage": {"prompt_tokens": 80, "completion_tokens": 24, "total_tokens": 104},
    }


def test_client_disables_thinking_and_records_normal_completion() -> None:
    client = ResponseClient([chat_response('{"ok":true}')])
    result, _ = client.complete_json(
        system="JSON만 출력", user="테스트", schema={"type": "object"}, max_tokens=64
    )
    assert result == {"ok": True}
    payload = client.payloads[0]
    assert payload["messages"][0]["content"].startswith("/no_think\n")
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert client.last_response_diagnostics == {
        "response_format": "json_schema",
        "finish_reason": "stop",
        "prompt_tokens": 80,
        "completion_tokens": 24,
        "total_tokens": 104,
        "structured_output_valid": True,
        "error_code": None,
    }


def test_non_stop_finish_reason_is_retried_then_rejected() -> None:
    client = ResponseClient([
        chat_response('{"ok":true}', finish_reason="length"),
        chat_response('{"ok":true}', finish_reason="length"),
    ])
    with pytest.raises(LLMStructuredOutputError):
        client.complete_json(system="JSON", user="test", schema={"type": "object"}, max_tokens=8)
    assert client.last_response_diagnostics["finish_reason"] == "length"
    assert client.last_response_diagnostics["error_code"] == "abnormal_finish_reason"


def test_valid_json_containing_special_model_tokens_is_rejected() -> None:
    contaminated = '{"reason":"눈 오는 밤에</think></s>"}'
    client = ResponseClient([chat_response(contaminated), chat_response(contaminated)])
    with pytest.raises(LLMStructuredOutputError):
        client.complete_json(system="JSON", user="test", schema={"type": "object"}, max_tokens=64)
    assert client.last_response_diagnostics["error_code"] == "special_token_contamination"


def test_incomplete_json_is_retried_then_reported_as_structured_error() -> None:
    client = ResponseClient([chat_response('{"ok":'), chat_response('{"ok":')])
    with pytest.raises(LLMStructuredOutputError):
        client.complete_json(system="JSON", user="test", schema={"type": "object"}, max_tokens=64)
    assert client.last_response_diagnostics["error_code"] == "invalid_response_shape_or_json"


def test_older_server_can_fall_back_to_no_template_kwargs_after_http_rejection() -> None:
    client = ResponseClient([
        LLMRequestError("unsupported", status_code=400),
        LLMRequestError("unsupported", status_code=400),
        chat_response('{"ok":true}'),
    ])
    result, _ = client.complete_json(
        system="JSON", user="test", schema={"type": "object"}, max_tokens=64
    )
    assert result == {"ok": True}
    assert [payload["response_format"]["type"] for payload in client.payloads] == [
        "json_schema", "json_object", "json_object"
    ]
    assert "chat_template_kwargs" in client.payloads[0]
    assert "chat_template_kwargs" in client.payloads[1]
    assert "chat_template_kwargs" not in client.payloads[2]
    assert client.payloads[2]["messages"][0]["content"].startswith("/no_think\n")


class SequenceReasonLLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int):
        self.calls.append({"system": system, "user": user, "schema": schema, "max_tokens": max_tokens})
        return self.responses.pop(0), 1.0


def ranked(song_id: str, title: str, tag: str) -> RankedSong:
    return RankedSong(
        song={
            "song_id": song_id,
            "title": title,
            "tags": [tag],
            "raw_tags": tag,
            "creator_id": f"creator-{song_id}",
            "creator_name": "Creator",
        },
        semantic_similarity=0.8,
        preference_boost=0.0,
        dislike_penalty=0.0,
        diversity_penalty=0.0,
        final_score=0.8,
        matched_preferences=[tag],
        matched_dislikes=[],
    )


def taste(*tags: str) -> TasteProfile:
    return TasteProfile(
        preferred_genres=list(tags),
        preferred_moods=[],
        preferred_instruments=[],
        preferred_vocals=[],
        listening_contexts=[],
        disliked_elements=[],
        unknown_information=[],
    )


def test_special_token_reason_falls_back_but_other_song_stays_qwen() -> None:
    bad = {"explanations": [{"song_id": "a", "reason": "soft 태그가 요청과 관련 있습니다.</think></s>"}]}
    good = {"explanations": [{"song_id": "b", "reason": "calm 태그가 요청한 차분한 분위기와 관련 있습니다."}]}
    llm = SequenceReasonLLM([bad, bad, good])
    explanations, _ = RecommendationService(llm=llm, semantic=object())._explain(
        taste("soft", "calm"), [ranked("a", "눈 오는 밤에", "soft"), ranked("b", "고요한 밤", "calm")]
    )
    assert explanations["a"].source == "metadata_fallback"
    assert explanations["a"].fallback_reason == "llm_grounding_validation_failed"
    assert explanations["a"].fallback_detail == "llm_special_token_contamination"
    assert explanations["b"].source == "qwen"
    assert all(call["max_tokens"] == 256 for call in llm.calls)
    assert all(call["user"].count('"song_id"') == 1 for call in llm.calls)

