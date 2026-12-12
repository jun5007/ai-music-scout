from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

import pytest

from app.evaluation import EvaluationService, EvaluationValidationError, PLAN_PATH, RATINGS_PATH
from app.database import DB_PATH
from app.main import app


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "processed" / "semantic_pilot" / "sample.jsonl"


def test_plan_uses_same_fixed_sample_and_top_five_per_method() -> None:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    sample_ids = {
        json.loads(line)["song_id"]
        for line in SAMPLE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert len(sample_ids) == 5_000
    assert plan["sample_size"] == 5_000
    assert plan["query_count"] == 5
    for query in plan["queries"]:
        assert len(query["methods"]["keyword"]) == 5
        assert len(query["methods"]["semantic"]) == 5
        union = {
            row["song_id"]
            for method in query["methods"].values()
            for row in method
        }
        assert union == {row["song_id"] for row in query["candidates"]}
        assert union.issubset(sample_ids)


def test_blind_view_hides_method_rank_scores_and_popularity() -> None:
    service = EvaluationService(PLAN_PATH, RATINGS_PATH)
    first_id = service.overview()["queries"][0]["id"]
    view = service.query_view(first_id)
    assert view["candidates"]
    for candidate in view["candidates"]:
        assert set(candidate) == {
            "song_id", "title", "tags", "rating", "listened", "playback_status",
            "song_url", "link_error", "playback",
        }
        assert candidate["song_url"] == f"https://suno.com/song/{candidate['song_id']}"
        assert candidate["playback"] == {
            "mode": "external_page",
            "provider": "suno",
            "url": candidate["song_url"],
            "permission_status": "unverified",
            "embedded_preview_allowed": False,
            "error": None,
        }


def test_all_unique_candidates_are_uuid_links_present_in_readonly_catalog() -> None:
    service = EvaluationService(PLAN_PATH, RATINGS_PATH)
    song_ids = {
        candidate["song_id"]
        for query in service.overview()["queries"]
        for candidate in service.query_view(query["id"])["candidates"]
    }
    assert len(song_ids) == 49
    assert all(str(uuid.UUID(song_id)) == song_id for song_id in song_ids)
    placeholders = ",".join("?" for _ in song_ids)
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        found = connection.execute(
            f"SELECT song_id FROM songs WHERE song_id IN ({placeholders})",
            tuple(song_ids),
        ).fetchall()
    assert {row[0] for row in found} == song_ids


def test_local_save_resume_and_metrics_only_for_completed_ratings(tmp_path: Path) -> None:
    ratings_path = tmp_path / "ratings.json"
    service = EvaluationService(PLAN_PATH, ratings_path)
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    first = plan["queries"][0]
    scores = [3, 2, 1, 0, 3, 2, 1, 0, 3, 2]
    judgments = {
        candidate["song_id"]: scores[index]
        for index, candidate in enumerate(first["candidates"])
    }
    listening = {
        candidate["song_id"]: {"listened": True, "playback_status": "playable"}
        for candidate in first["candidates"]
    }
    overview = service.save(first["id"], judgments, listening)
    assert overview["queries"][0]["complete"] is True
    assert overview["queries"][0]["listened"] == first["candidate_count"]

    resumed = EvaluationService(PLAN_PATH, ratings_path)
    view = resumed.query_view(first["id"])
    assert all(candidate["rating"] is not None for candidate in view["candidates"])
    metrics = resumed.metrics()
    assert metrics["completed_query_comparisons"] == 1
    assert metrics["listening_completed_query_comparisons"] == 1
    for method in metrics["results"][0]["methods"].values():
        assert method["complete"] is True
        assert method["listening"]["complete"] is True
        assert 0 <= method["precision_at_5"] <= 1
        assert 0 <= method["ndcg_at_5"] <= 1

    stored = json.loads(ratings_path.read_text(encoding="utf-8"))
    assert set(stored) == {"version", "evaluation_id", "updated_at_utc", "judgments", "listening"}
    assert stored["version"] == 2
    assert "evaluator" not in stored and "name" not in stored and "email" not in stored


def test_version_one_ratings_are_preserved_when_listening_state_is_added(tmp_path: Path) -> None:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    query = plan["queries"][0]
    song_id = query["candidates"][0]["song_id"]
    ratings_path = tmp_path / "ratings.json"
    ratings_path.write_text(json.dumps({
        "version": 1,
        "evaluation_id": plan["evaluation_id"],
        "updated_at_utc": None,
        "judgments": {query["id"]: {song_id: 3}},
    }), encoding="utf-8")
    service = EvaluationService(PLAN_PATH, ratings_path)
    service.save(query["id"], listening={
        song_id: {"listened": True, "playback_status": "playable"},
    })
    stored = json.loads(ratings_path.read_text(encoding="utf-8"))
    assert stored["judgments"][query["id"]][song_id] == 3
    assert stored["listening"][query["id"]][song_id]["listened"] is True


def test_unjudgeable_is_not_converted_to_zero(tmp_path: Path) -> None:
    service = EvaluationService(PLAN_PATH, tmp_path / "ratings.json")
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    query = plan["queries"][0]
    judgments = {candidate["song_id"]: 2 for candidate in query["candidates"]}
    judgments[query["candidates"][0]["song_id"]] = "unjudgeable"
    service.save(query["id"], judgments)
    metrics = service.metrics()["results"][0]
    assert metrics["complete_for_comparison"] is False
    assert any(not method["complete"] for method in metrics["methods"].values())


def test_unavailable_is_not_listened_or_counted_as_zero(tmp_path: Path) -> None:
    service = EvaluationService(PLAN_PATH, tmp_path / "ratings.json")
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    query = plan["queries"][0]
    judgments = {candidate["song_id"]: 3 for candidate in query["candidates"]}
    listening = {
        candidate["song_id"]: {"listened": True, "playback_status": "playable"}
        for candidate in query["candidates"]
    }
    unavailable_id = query["candidates"][0]["song_id"]
    listening[unavailable_id] = {"listened": True, "playback_status": "unavailable"}
    service.save(query["id"], judgments, listening)
    view = service.query_view(query["id"])
    unavailable = next(row for row in view["candidates"] if row["song_id"] == unavailable_id)
    assert unavailable["listened"] is False
    assert unavailable["playback_status"] == "unavailable"
    metrics = service.metrics()["results"][0]
    assert metrics["complete_for_comparison"] is True
    assert metrics["complete_for_listening_comparison"] is False


def test_invalid_score_is_rejected(tmp_path: Path) -> None:
    service = EvaluationService(PLAN_PATH, tmp_path / "ratings.json")
    view = service.query_view(service.overview()["queries"][0]["id"])
    with pytest.raises(EvaluationValidationError):
        service.save(view["id"], {view["candidates"][0]["song_id"]: 4})


def test_evaluation_routes_and_template() -> None:
    paths = {route.path for route in app.routes}
    assert {"/evaluate", "/api/evaluation/state", "/api/evaluation/ratings", "/api/evaluation/metrics"}.issubset(paths)
    template = (ROOT / "app" / "templates" / "evaluation.html").read_text(encoding="utf-8")
    assert "검색 방식 블라인드" in template
    assert "판단 불가" in template
    assert "AI 유사도" not in template
    assert "Suno에서 듣기" in template
    assert 'target="_blank"' in template
    assert 'rel="noopener noreferrer"' in template
    assert "들어봤음" in template
    assert "재생 불가" in template
    assert "audio_url" not in template
    assert "<audio" not in template
    assert "<iframe" not in template
