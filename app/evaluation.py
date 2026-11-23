"""Local, anonymous blind-evaluation storage and metric calculation."""

from __future__ import annotations

import json
import math
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "data" / "processed" / "evaluation"
EVALUATION_DIR = Path(
    os.environ.get("AI_MUSIC_SCOUT_EVALUATION_DIR", DEFAULT_EVALUATION_DIR)
).expanduser().resolve()
PLAN_PATH = EVALUATION_DIR / "step11_plan.json"
RATINGS_PATH = EVALUATION_DIR / "step11_ratings.json"
VALID_SCORES = {0, 1, 2, 3, "unjudgeable"}
VALID_PLAYBACK_STATES = {"not_reported", "playable", "unavailable"}


class EvaluationUnavailableError(RuntimeError):
    pass


class EvaluationValidationError(ValueError):
    pass


class EvaluationService:
    def __init__(self, plan_path: Path = PLAN_PATH, ratings_path: Path = RATINGS_PATH):
        self.plan_path = Path(plan_path).resolve()
        self.ratings_path = Path(ratings_path).resolve()
        self._lock = threading.RLock()

    def _plan(self) -> dict[str, Any]:
        if not self.plan_path.is_file():
            raise EvaluationUnavailableError(
                "평가 계획이 없습니다. step11_prepare_evaluation.py를 먼저 실행해 주세요."
            )
        plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        if plan.get("sample_size") != 5_000 or plan.get("query_count") != 5:
            raise EvaluationUnavailableError("평가 계획의 표본 또는 질의 수가 올바르지 않습니다.")
        return plan

    def _empty_ratings(self, plan: dict[str, Any]) -> dict[str, Any]:
        return {
            "version": 2,
            "evaluation_id": plan["evaluation_id"],
            "updated_at_utc": None,
            "judgments": {},
            "listening": {},
        }

    def _ratings(self, plan: dict[str, Any]) -> dict[str, Any]:
        if not self.ratings_path.is_file():
            return self._empty_ratings(plan)
        ratings = json.loads(self.ratings_path.read_text(encoding="utf-8"))
        if ratings.get("evaluation_id") != plan["evaluation_id"]:
            raise EvaluationUnavailableError("평가 결과와 평가 계획의 ID가 일치하지 않습니다.")
        # Version 1 stored only relevance judgments. Keep them intact and add
        # empty listening state lazily when an older local file is reopened.
        ratings.setdefault("judgments", {})
        ratings.setdefault("listening", {})
        return ratings

    @staticmethod
    def _song_url(song_id: str) -> str | None:
        try:
            parsed = uuid.UUID(song_id)
        except (ValueError, AttributeError, TypeError):
            return None
        if str(parsed) != song_id.lower():
            return None
        return f"https://suno.com/song/{song_id}"

    @staticmethod
    def _query_by_id(plan: dict[str, Any], query_id: str) -> dict[str, Any]:
        for query in plan["queries"]:
            if query["id"] == query_id:
                return query
        raise EvaluationValidationError("알 수 없는 평가 질의입니다.")

    def overview(self) -> dict[str, Any]:
        plan = self._plan()
        ratings = self._ratings(plan)
        items = []
        total_rated = 0
        total_candidates = 0
        total_listened = 0
        total_unavailable = 0
        for query in plan["queries"]:
            judgments = ratings["judgments"].get(query["id"], {})
            listening = ratings["listening"].get(query["id"], {})
            rated = sum(song["song_id"] in judgments for song in query["candidates"])
            listened = sum(
                listening.get(song["song_id"], {}).get("listened") is True
                for song in query["candidates"]
            )
            unavailable = sum(
                listening.get(song["song_id"], {}).get("playback_status") == "unavailable"
                for song in query["candidates"]
            )
            total_rated += rated
            total_listened += listened
            total_unavailable += unavailable
            total_candidates += query["candidate_count"]
            items.append({
                "id": query["id"],
                "query": query["query"],
                "type": query["type"],
                "rated": rated,
                "candidate_count": query["candidate_count"],
                "complete": rated == query["candidate_count"],
                "listened": listened,
                "unavailable": unavailable,
            })
        return {
            "evaluation_id": plan["evaluation_id"],
            "sample_size": plan["sample_size"],
            "seed": plan["seed"],
            "queries": items,
            "rated": total_rated,
            "candidate_count": total_candidates,
            "complete": total_rated == total_candidates,
            "listened": total_listened,
            "unavailable": total_unavailable,
            "updated_at_utc": ratings.get("updated_at_utc"),
        }

    def query_view(self, query_id: str) -> dict[str, Any]:
        plan = self._plan()
        query = self._query_by_id(plan, query_id)
        ratings = self._ratings(plan)
        judgments = ratings["judgments"].get(query_id, {})
        listening = ratings["listening"].get(query_id, {})
        # Do not return methods, ranks, scores or popularity to the evaluator.
        candidates = []
        for song in query["candidates"]:
            state = listening.get(song["song_id"], {})
            song_url = self._song_url(song["song_id"])
            playback = {
                "mode": "external_page",
                "provider": "suno",
                "url": song_url,
                "permission_status": "unverified",
                "embedded_preview_allowed": False,
                "error": None if song_url else "곡 ID가 올바른 UUID 형식이 아닙니다.",
            }
            candidates.append({
                "song_id": song["song_id"],
                "title": song["title"],
                "tags": song["tags"],
                "rating": judgments.get(song["song_id"]),
                "listened": state.get("listened", False),
                "playback_status": state.get("playback_status", "not_reported"),
                "song_url": song_url,
                "link_error": None if song_url else "곡 ID가 올바른 UUID 형식이 아닙니다.",
                "playback": playback,
            })
        return {
            "id": query["id"],
            "query": query["query"],
            "type": query["type"],
            "candidate_count": query["candidate_count"],
            "candidates": candidates,
        }

    def save(
        self,
        query_id: str,
        judgments: dict[str, int | str] | None = None,
        listening: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            plan = self._plan()
            query = self._query_by_id(plan, query_id)
            allowed_ids = {song["song_id"] for song in query["candidates"]}
            judgments = judgments or {}
            listening = listening or {}
            if not judgments and not listening:
                raise EvaluationValidationError("저장할 평가 또는 청취 상태가 없습니다.")
            if not set(judgments).issubset(allowed_ids):
                raise EvaluationValidationError("평가 후보에 없는 곡 ID가 포함됐습니다.")
            if not set(listening).issubset(allowed_ids):
                raise EvaluationValidationError("평가 후보에 없는 청취 상태가 포함됐습니다.")
            normalized: dict[str, int | str] = {}
            for song_id, value in judgments.items():
                if isinstance(value, bool) or value not in VALID_SCORES:
                    raise EvaluationValidationError("평가 점수는 0~3 또는 판단 불가여야 합니다.")
                normalized[song_id] = value
            normalized_listening: dict[str, dict[str, Any]] = {}
            for song_id, state in listening.items():
                if not isinstance(state, dict):
                    raise EvaluationValidationError("청취 상태 형식이 올바르지 않습니다.")
                listened = state.get("listened", False)
                playback_status = state.get("playback_status", "not_reported")
                if not isinstance(listened, bool) or playback_status not in VALID_PLAYBACK_STATES:
                    raise EvaluationValidationError("청취 또는 재생 가능 상태가 올바르지 않습니다.")
                if playback_status == "unavailable":
                    listened = False
                elif listened:
                    playback_status = "playable"
                normalized_listening[song_id] = {
                    "listened": listened,
                    "playback_status": playback_status,
                }
            ratings = self._ratings(plan)
            if normalized:
                ratings["judgments"].setdefault(query_id, {}).update(normalized)
            if normalized_listening:
                ratings["listening"].setdefault(query_id, {}).update(normalized_listening)
            ratings["version"] = 2
            ratings["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            self.ratings_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.ratings_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(ratings, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.ratings_path)
        return self.overview()

    @staticmethod
    def _dcg(scores: list[int]) -> float:
        return sum((2**score - 1) / math.log2(index + 2) for index, score in enumerate(scores))

    def _score_metrics(self, values: list[Any]) -> dict[str, Any]:
        complete = len(values) == 5 and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in values
        )
        if not complete:
            return {"complete": False}
        scores = [int(value) for value in values]
        precision = sum(score >= 2 for score in scores) / 5
        dcg = self._dcg(scores)
        ideal = self._dcg(sorted(scores, reverse=True))
        return {
            "complete": True,
            "precision_at_5": round(precision, 4),
            "ndcg_at_5": round(dcg / ideal, 4) if ideal > 0 else 0.0,
            "graded_relevance": scores,
        }

    def metrics(self) -> dict[str, Any]:
        plan = self._plan()
        ratings = self._ratings(plan)
        results: list[dict[str, Any]] = []
        metadata_completed_queries = 0
        listening_completed_queries = 0
        for query in plan["queries"]:
            judgments = ratings["judgments"].get(query["id"], {})
            listening = ratings["listening"].get(query["id"], {})
            method_metrics: dict[str, Any] = {}
            both_metadata_complete = True
            both_listening_complete = True
            for method_name, ranking in query["methods"].items():
                values = [judgments.get(row["song_id"]) for row in ranking]
                metadata_metrics = self._score_metrics(values)
                listening_values = [
                    judgments.get(row["song_id"])
                    if listening.get(row["song_id"], {}).get("listened") is True
                    and listening.get(row["song_id"], {}).get("playback_status") != "unavailable"
                    else None
                    for row in ranking
                ]
                listening_metrics = self._score_metrics(listening_values)
                both_metadata_complete &= metadata_metrics["complete"]
                both_listening_complete &= listening_metrics["complete"]
                # Keep legacy fields as the metadata result and add an explicit
                # listening-only result for callers introduced by this update.
                method_metrics[method_name] = {
                    **metadata_metrics,
                    "metadata": metadata_metrics,
                    "listening": listening_metrics,
                }
            item = {
                "id": query["id"],
                "query": query["query"],
                "methods": method_metrics,
                "complete_for_comparison": both_metadata_complete,
                "complete_for_listening_comparison": both_listening_complete,
            }
            if both_metadata_complete:
                metadata_completed_queries += 1
                item["top5_overlap_ratio"] = round(query["overlap_count"] / 5, 4)
            if both_listening_complete:
                listening_completed_queries += 1
                item["listening_top5_overlap_ratio"] = round(query["overlap_count"] / 5, 4)
            results.append(item)
        return {
            "evaluation_id": plan["evaluation_id"],
            "metric_definition": {
                "relevant": "human score >= 2",
                "precision_at_5": "relevant results / 5",
                "ndcg_at_5": "graded relevance 0-3; IDCG from the same method's five judged results",
                "unrated_or_unjudgeable": "excluded; method remains incomplete",
                "listening": "all five results must be self-reported as listened and have numeric scores",
                "playback_unavailable": "excluded; never converted to zero",
            },
            "completed_query_comparisons": metadata_completed_queries,
            "metadata_completed_query_comparisons": metadata_completed_queries,
            "listening_completed_query_comparisons": listening_completed_queries,
            "total_queries": len(plan["queries"]),
            "results": results,
        }


evaluation_service = EvaluationService()
