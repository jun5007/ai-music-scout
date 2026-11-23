"""Local-only quality ratings and a cautious pilot chart."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.database import songs_by_ids


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORE = PROJECT_ROOT / "data" / "processed" / "community" / "ratings.json"


class CommunityValidationError(ValueError):
    pass


class CommunityService:
    """Stores no identity data: a browser-generated opaque UUID is the only voter key."""

    def __init__(
        self,
        store_path: Path = DEFAULT_STORE,
        song_lookup: Callable[[list[str]], dict] = songs_by_ids,
    ) -> None:
        self.store_path = store_path
        self.song_lookup = song_lookup
        self._lock = threading.Lock()

    def _read(self) -> dict:
        if not self.store_path.exists():
            return {"version": 1, "ratings": {}}
        try:
            payload = json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CommunityValidationError("로컬 평점 파일을 읽을 수 없습니다.") from exc
        if not isinstance(payload.get("ratings"), dict):
            raise CommunityValidationError("로컬 평점 파일 형식이 올바르지 않습니다.")
        return payload

    def _write(self, payload: dict) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = self.store_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, self.store_path)

    @staticmethod
    def _validate_rater_id(rater_id: str) -> str:
        import uuid

        try:
            return str(uuid.UUID(rater_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise CommunityValidationError("평가자 식별자는 익명 UUID여야 합니다.") from exc

    def save_rating(self, song_id: str, rater_id: str, score: int) -> dict:
        rater_id = self._validate_rater_id(rater_id)
        if type(score) is not int or score not in {1, 2, 3, 4, 5}:
            raise CommunityValidationError("곡 품질 평점은 1~5의 정수여야 합니다.")
        if not self.song_lookup([song_id]).get(song_id):
            raise CommunityValidationError("서비스 카탈로그에서 곡을 찾을 수 없습니다.")
        with self._lock:
            payload = self._read()
            song_ratings = payload["ratings"].setdefault(song_id, {})
            updated = rater_id in song_ratings
            song_ratings[rater_id] = score
            self._write(payload)
        return {"saved": True, "updated": updated, "song_id": song_id, "score": score}

    def chart(self, limit: int = 30) -> dict:
        limit = max(1, min(int(limit), 48))
        payload = self._read()
        aggregates = []
        for song_id, ratings in payload["ratings"].items():
            values = [v for v in ratings.values() if isinstance(v, int) and 1 <= v <= 5]
            if not values:
                continue
            # Small samples shrink toward neutral 3.0; prior weight is five ratings.
            score = (sum(values) + 3.0 * 5) / (len(values) + 5)
            aggregates.append((song_id, score, len(values), sum(values) / len(values)))
        aggregates.sort(key=lambda item: (-item[1], -item[2], item[0]))
        selected = aggregates[:limit]
        rows = self.song_lookup([item[0] for item in selected])
        entries = []
        for rank, (song_id, score, count, average) in enumerate(selected, 1):
            if song_id not in rows:
                continue
            entries.append(
                {
                    "rank": rank,
                    "song": rows[song_id],
                    "pilot_score": round(score, 4),
                    "average_rating": round(average, 3),
                    "rating_count": count,
                }
            )
        return {
            "entries": entries,
            "rating_count": sum(item[2] for item in aggregates),
            "song_count": len(aggregates),
            "method": "Bayesian shrinkage: neutral prior 3.0 × 5 ratings",
            "notice": "소규모 로컬 파일럿 차트이며 숨은 명곡 또는 음악 품질을 확정하지 않습니다.",
        }

    def my_ratings(self, rater_id: str) -> list[dict]:
        rater_id = self._validate_rater_id(rater_id)
        payload = self._read()
        pairs = [(song_id, scores[rater_id]) for song_id, scores in payload["ratings"].items() if rater_id in scores]
        songs = self.song_lookup([song_id for song_id, _ in pairs])
        return [{"song": songs[song_id], "score": score} for song_id, score in pairs if song_id in songs]


community_service = CommunityService()
