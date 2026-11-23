from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.main as main_module
import app.recommendation as recommendation_module
from app.recommendation import (
    LLMRequestError,
    LocalLlamaServerClient,
    RecommendationError,
    RecommendationService,
)
from app.semantic_search import SemanticHit, SemanticPage


ROOT = Path(__file__).resolve().parents[1]


class FakeGroundedLLM:
    def status(self) -> dict:
        return {"available": True, "model_id": "fixture-qwen", "endpoint": "fixture://local"}

    def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int):
        del system, max_tokens
        if "preferred_genres" in schema.get("properties", {}):
            return {
                "preferred_genres": [],
                "preferred_moods": ["몽환적", "조용한"],
                "preferred_instruments": [],
                "preferred_vocals": [],
                "listening_contexts": ["비 오는 날", "혼자 산책"],
                "disliked_elements": [],
                "unknown_information": ["보컬 선호", "악기 선호"],
            }, 12.5
        payload = json.loads(user.split("\n이전 출력", 1)[0])
        rows = []
        for song in payload["songs"]:
            evidence = song["verified_evidence"][0]
            rows.append({
                "song_id": song["song_id"],
                "reason": (
                    f"{evidence['value']} 태그는 요청한 "
                    f"{evidence['matched_preference']} 조건과 관련 있습니다."
                ),
            })
        return {"explanations": rows}, 18.0


class FakeSemantic:
    def __init__(self, song_ids: list[str]) -> None:
        self.song_ids = song_ids

    def artifact_status(self) -> dict:
        return {"available": True, "sample_size": 5_000}

    def search(self, query: str, page: int, page_size: int) -> SemanticPage:
        assert query
        assert (page, page_size) == (1, 48)
        return SemanticPage(
            hits=[SemanticHit(song_id=song_id, similarity=0.91 - index * 0.01, rank=index + 1)
                  for index, song_id in enumerate(self.song_ids)],
            query=query,
            page=1,
            page_size=48,
            has_previous=False,
            has_next=False,
            initialization_ms=0.0,
            search_ms=3.0,
            total_ms=3.0,
            from_cache=False,
        )


def _songs() -> dict[str, dict]:
    return {
        f"00000000-0000-4000-8000-{index:012d}": {
            "song_id": f"00000000-0000-4000-8000-{index:012d}",
            "title": f"Ambient Walk {index}",
            "raw_tags": "ambient, piano, calm",
            "tags": ["ambient", "piano", "calm"],
            "creator_id": f"creator-{index}",
            "creator_name": f"Creator {index}",
            "play_range": "0–10",
            "upvote_range": "0–2",
            "suno_url": f"https://suno.com/song/00000000-0000-4000-8000-{index:012d}",
            "initial": "A",
            "art_hue": 220,
            "art_hue_secondary": 276,
        }
        for index in range(1, 9)
    }


def test_base_url_model_and_timeout_environment_are_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_MUSIC_SCOUT_LLM_BASE_URL", "http://127.0.0.1:18080/v1/")
    monkeypatch.setenv("AI_MUSIC_SCOUT_LLM_MODEL_ID", "qwen3-local-alias")
    monkeypatch.setenv("AI_MUSIC_SCOUT_LLM_TIMEOUT_SECONDS", "245")
    monkeypatch.setenv("AI_MUSIC_SCOUT_LLM_HEALTH_TIMEOUT_SECONDS", "4")
    client = LocalLlamaServerClient()
    assert client.server_url == "http://127.0.0.1:18080"
    assert client.api_base_url == "http://127.0.0.1:18080/v1"
    assert client._endpoint("/chat/completions") == "http://127.0.0.1:18080/v1/chat/completions"
    assert client._endpoint("/health") == "http://127.0.0.1:18080/health"
    assert client.model_id == "qwen3-local-alias"
    assert client.timeout == 245
    assert client.health_timeout == 4


def test_configured_api_model_id_is_reported_in_recommendation_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    songs = _songs()
    llm = FakeGroundedLLM()
    llm.model_id = "qwen3-server-alias"
    monkeypatch.setattr(recommendation_module, "songs_by_ids", lambda ids: {song_id: songs[song_id] for song_id in ids})
    result = RecommendationService(llm=llm, semantic=FakeSemantic(list(songs))).recommend(
        "비 오는 날 조용한 ambient 음악", limit=8
    )
    assert result["model"]["id"] == "qwen3-server-alias"


def test_custom_remote_endpoint_remains_blocked_without_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_MUSIC_SCOUT_ALLOW_CUSTOM_LLM_ENDPOINT", raising=False)
    with pytest.raises(RecommendationError):
        LocalLlamaServerClient(base_url="https://gpu.example.edu:18080")


def test_health_probe_falls_back_to_openai_models_endpoint() -> None:
    class ProbeClient(LocalLlamaServerClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:18080")
            self.paths: list[str] = []

        def _request(self, path, payload=None, *, timeout=None):
            del payload, timeout
            self.paths.append(path)
            if path == "/health":
                raise LLMRequestError("health unavailable", status_code=404)
            return {"data": [{"id": self.model_id}]}

    client = ProbeClient()
    status = client.status()
    assert status["available"] is True
    assert status["probe"] == "models"
    assert client.paths == ["/health", "/models"]


def test_json_schema_rejection_retries_once_with_json_object() -> None:
    class FormatClient(LocalLlamaServerClient):
        def __init__(self) -> None:
            super().__init__(base_url="http://127.0.0.1:18080")
            self.formats: list[str] = []

        def _request(self, path, payload=None, *, timeout=None):
            del timeout
            assert path == "/chat/completions"
            self.formats.append(payload["response_format"]["type"])
            if len(self.formats) == 1:
                raise LLMRequestError("unsupported", status_code=400)
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            }

    client = FormatClient()
    result, elapsed = client.complete_json(system="JSON", user="test", schema={"type": "object"}, max_tokens=10)
    assert result == {"ok": True}
    assert elapsed >= 0
    assert client.formats == ["json_schema", "json_object"]
    assert client.last_response_diagnostics["finish_reason"] == "stop"
    assert client.last_response_diagnostics["completion_tokens"] == 4


def test_mock_qwen_e5_rerank_and_grounded_explanations_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    songs = _songs()
    monkeypatch.setattr(recommendation_module, "songs_by_ids", lambda ids: {song_id: songs[song_id] for song_id in ids})
    service = RecommendationService(llm=FakeGroundedLLM(), semantic=FakeSemantic(list(songs)))
    result = service.recommend("비 오는 날 혼자 산책할 때 듣기 좋은 몽환적이고 조용한 음악", limit=8)
    assert result["sample_size"] == 5_000
    assert len(result["songs"]) == 8
    assert set(song["song_id"] for song in result["songs"]) == set(songs)
    assert all("calm" in [term.casefold() for term in song["evidence_terms"]] for song in result["songs"])
    assert all(song["recommendation_reason_source"] == "qwen" for song in result["songs"])
    assert all(song["evidence_details"][0]["source_type"] == "tag" for song in result["songs"])
    assert result["explanation_status"] == {"llm_count": 8, "fallback_count": 0, "fallback_used": False}
    assert all("ambient" in song["raw_tags"] for song in result["songs"])
    assert result["profile"]["unknown_information"] == ["보컬 선호", "악기 선호"]


def test_fastapi_and_browser_contract_keep_recommendation_and_song_handoff_routes() -> None:
    paths = {route.path for route in main_module.app.routes}
    script = (ROOT / "app" / "static" / "recommendation.js").read_text(encoding="utf-8")
    assert {"/recommend", "/api/recommendations", "/api/recommendations/status"} <= paths
    assert "renderProfile(payload.profile)" in script
    assert "renderSongs(payload.songs)" in script
    assert "/mentors?song_id=${songId}" in script
    assert "/dance?song_id=${songId}" in script


def test_configuration_example_and_launcher_separate_model_id_from_model_path() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    launcher = (ROOT / "scripts" / "run_web_with_llm.py").read_text(encoding="utf-8")
    assert "AI_MUSIC_SCOUT_LLM_BASE_URL=http://127.0.0.1:8081\n" in env_example
    assert "AI_MUSIC_SCOUT_LLM_MODEL_ID=Qwen/Qwen3-4B-GGUF" in env_example
    assert "AI_MUSIC_SCOUT_LLM_MODEL_PATH=" in env_example
    assert '"AI_MUSIC_SCOUT_LLM_MODEL_PATH"' in launcher
    assert '"AI_MUSIC_SCOUT_LLM_MODEL",' not in launcher
    assert "if health_ready():" in launcher
    assert "if port_open():" in launcher
    assert "기존 localhost LLM 서버를 재사용" in launcher
