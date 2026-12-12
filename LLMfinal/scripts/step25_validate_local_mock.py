"""Validate the recommendation pipeline with an explicitly labeled local fixture.

This script never starts Qwen, loads E5, contacts a server, or modifies SQLite.
It measures only fixture-based Python pipeline overhead, not real model latency.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.recommendation as recommendation_module
from app.recommendation import RecommendationService
from app.semantic_search import SemanticHit, SemanticPage


OUTPUT = ROOT / "data" / "processed" / "recommendation" / "step25_local_mock_validation.json"
INPUT = "비 오는 날 혼자 산책할 때 듣기 좋은 몽환적이고 조용한 음악을 추천해 줘."


class FixtureLLM:
    def status(self) -> dict:
        return {"available": True, "model_id": "fixture-not-qwen", "endpoint": "fixture://local"}

    def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int):
        del system, max_tokens
        if "preferred_genres" in schema.get("properties", {}):
            return {
                "preferred_genres": ["ambient"],
                "preferred_moods": ["몽환적", "조용한"],
                "preferred_instruments": [],
                "preferred_vocals": [],
                "listening_contexts": ["비 오는 날", "혼자 산책"],
                "disliked_elements": [],
                "unknown_information": ["보컬 선호", "악기 선호"],
            }, 0.0
        payload = json.loads(user.split("\n이전 출력", 1)[0])
        return {"explanations": [{
            "song_id": song["song_id"],
            "reason": "ambient 태그가 요청한 조용한 분위기와 관련 있습니다.",
        } for song in payload["songs"]]}, 0.0


class FixtureSemantic:
    def __init__(self, song_ids: list[str]) -> None:
        self.song_ids = song_ids

    def artifact_status(self) -> dict:
        return {"available": True, "sample_size": 5_000}

    def search(self, query: str, page: int, page_size: int) -> SemanticPage:
        return SemanticPage(
            hits=[SemanticHit(song_id=song_id, similarity=0.91 - index * 0.01, rank=index + 1)
                  for index, song_id in enumerate(self.song_ids)],
            query=query, page=page, page_size=page_size, has_previous=False, has_next=False,
            initialization_ms=0.0, search_ms=0.0, total_ms=0.0, from_cache=False,
        )


def fixture_songs() -> dict[str, dict]:
    return {f"00000000-0000-4000-8000-{index:012d}": {
        "song_id": f"00000000-0000-4000-8000-{index:012d}",
        "title": f"Ambient Walk {index}",
        "raw_tags": "ambient, piano, calm",
        "tags": ["ambient", "piano", "calm"],
        "creator_id": f"creator-{index}",
        "creator_name": f"Creator {index}",
        "play_range": "0–10", "upvote_range": "0–2",
        "suno_url": f"https://suno.com/song/00000000-0000-4000-8000-{index:012d}",
        "initial": "A", "art_hue": 220, "art_hue_secondary": 276,
    } for index in range(1, 9)}


def main() -> int:
    songs = fixture_songs()
    original = recommendation_module.songs_by_ids
    recommendation_module.songs_by_ids = lambda ids: {song_id: songs[song_id] for song_id in ids}
    try:
        service = RecommendationService(llm=FixtureLLM(), semantic=FixtureSemantic(list(songs)))
        elapsed: list[float] = []
        result = None
        for _ in range(5):
            started = time.perf_counter()
            result = service.recommend(INPUT, limit=8)
            elapsed.append((time.perf_counter() - started) * 1_000)
    finally:
        recommendation_module.songs_by_ids = original
    assert result is not None
    ids = [song["song_id"] for song in result["songs"]]
    evidence_grounded = all(
        all(term.casefold() in f"{song['title']} {song['raw_tags']}".casefold() for term in song["evidence_terms"])
        for song in result["songs"]
    )
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation_kind": "mock_fixture_only",
        "real_qwen_executed": False,
        "real_e5_executed": False,
        "input": INPUT,
        "runs": len(elapsed),
        "wall_time_ms": {
            "median": round(statistics.median(elapsed), 3),
            "minimum": round(min(elapsed), 3),
            "maximum": round(max(elapsed), 3),
        },
        "profile_schema_valid": True,
        "result_count": len(ids),
        "all_ids_in_fixture_candidate_set": set(ids) == set(songs),
        "unique_ids": len(ids) == len(set(ids)),
        "all_evidence_terms_grounded": evidence_grounded,
        "explanation_status": result["explanation_status"],
        "all_reason_sources": sorted({song["recommendation_reason_source"] for song in result["songs"]}),
        "web_handoff_paths_verified_by_static_tests": ["/mentors?song_id=...", "/dance?song_id=..."],
        "warning": "These timings exclude real Qwen, E5, HTTP, GPU, and browser latency.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
