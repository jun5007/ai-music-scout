from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.database import search_songs, songs_by_ids
from app.main import app
from app.semantic_search import (
    EXPECTED_DIMENSION,
    MAX_QUERY_LENGTH,
    SemanticQueryError,
    SemanticSearchService,
    SemanticUnavailableError,
)


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "processed" / "semantic_pilot"


class FakeModel:
    def get_embedding_dimension(self) -> int:
        return EXPECTED_DIMENSION

    def encode(self, texts, **kwargs):
        matrix = np.zeros((len(texts), EXPECTED_DIMENSION), dtype=np.float32)
        matrix[:, 0] = 1.0
        return matrix


def test_semantic_service_reuses_one_model_and_query_cache() -> None:
    calls: list[tuple[str, str, str]] = []

    def loader(model_id: str, revision: str, device: str):
        calls.append((model_id, revision, device))
        return FakeModel()

    service = SemanticSearchService(PILOT, model_loader=loader)
    first = service.search("비 오는 밤의 피아노", page_size=5)
    second = service.search("비 오는 밤의 피아노", page_size=5)

    assert len(calls) == 1
    assert len(first.hits) == 5
    assert first.initialization_ms > 0
    assert first.from_cache is False
    assert second.initialization_ms == 0
    assert second.from_cache is True
    assert [hit.song_id for hit in first.hits] == [hit.song_id for hit in second.hits]
    assert len(songs_by_ids([hit.song_id for hit in first.hits])) == 5


def test_semantic_input_limits() -> None:
    assert SemanticSearchService.normalize_query("  잔잔한   피아노  ") == "잔잔한 피아노"
    with pytest.raises(SemanticQueryError):
        SemanticSearchService.normalize_query("   ")
    with pytest.raises(SemanticQueryError):
        SemanticSearchService.normalize_query("가" * (MAX_QUERY_LENGTH + 1))
    with pytest.raises(SemanticQueryError):
        SemanticSearchService.normalize_query("정상\u0007검색")


def test_missing_semantic_files_do_not_break_keyword_search(tmp_path: Path) -> None:
    unavailable = SemanticSearchService(tmp_path, model_loader=lambda *_: FakeModel())
    assert unavailable.artifact_status()["available"] is False
    with pytest.raises(SemanticUnavailableError):
        unavailable.search("피아노")
    assert search_songs(query="Scarlet Touch").songs


def test_semantic_routes_and_ui_contract() -> None:
    paths = {route.path for route in app.routes}
    assert {"/api/semantic-search", "/api/semantic/status"}.issubset(paths)
    template = (ROOT / "app" / "templates" / "index.html").read_text(encoding="utf-8")
    assert "AI 의미 검색" in template
    assert "AI 검색 실험 · 5,000곡 대상" in template
    assert "코사인 유사도" in template
    assert "품질 점수" in template
    assert "audio_url" not in template

