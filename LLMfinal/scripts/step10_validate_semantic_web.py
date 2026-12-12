"""Validate STEP 10 with the real local model and create a blank human rubric."""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.database import DB_PATH, songs_by_ids  # noqa: E402
from app.semantic_search import semantic_service  # noqa: E402
from scripts.step09_semantic_search_pilot import TEST_QUERIES  # noqa: E402


EVALUATION_PATH = ROOT / "reports" / "step10_semantic_search_evaluation.csv"
METRICS_PATH = ROOT / "data" / "processed" / "semantic_pilot" / "step10_web_validation.json"


def rss_mib() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def main() -> int:
    db_before = (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns)
    sample_mtime = semantic_service.sample_path.stat().st_mtime_ns
    embedding_mtime = semantic_service.embedding_path.stat().st_mtime_ns
    process_started = time.perf_counter()
    rss_before = rss_mib()
    rows: list[dict[str, object]] = []
    search_times: list[float] = []
    all_ids: set[str] = set()
    first_initialization_ms = 0.0

    for query_number, item in enumerate(TEST_QUERIES, start=1):
        result = semantic_service.search(item["query"], page=1, page_size=5)
        if query_number == 1:
            first_initialization_ms = result.initialization_ms
        search_times.append(result.search_ms)
        songs = songs_by_ids([hit.song_id for hit in result.hits])
        if len(result.hits) != 5 or len(songs) != 5:
            raise RuntimeError(f"Q{query_number}: DB 연결 결과가 5곡이 아닙니다.")
        for hit in result.hits:
            song = songs[hit.song_id]
            all_ids.add(hit.song_id)
            rows.append(
                {
                    "query_number": query_number,
                    "query": item["query"],
                    "rank": hit.rank,
                    "song_id": hit.song_id,
                    "title": song["title"],
                    "creator": song["creator_name"],
                    "tags": song["raw_tags"],
                    "cosine_similarity": f"{hit.similarity:.6f}",
                    "human_relevance_0_to_3": "",
                    "human_notes": "",
                }
            )

    EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EVALUATION_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    status = semantic_service.artifact_status()
    metrics = {
        "queries": len(TEST_QUERIES),
        "result_rows": len(rows),
        "unique_result_song_ids": len(all_ids),
        "all_results_linked_to_read_only_db": True,
        "model_id": status.get("model_id"),
        "revision": status.get("revision"),
        "embedding_dimension": status.get("embedding_dimension"),
        "sample_size": status.get("sample_size"),
        "first_initialization_ms": round(first_initialization_ms, 3),
        "search_ms_min": round(min(search_times), 3),
        "search_ms_median": round(statistics.median(search_times), 3),
        "search_ms_max": round(max(search_times), 3),
        "search_ms_all": [round(value, 3) for value in search_times],
        "rss_before_mib": round(rss_before, 2),
        "rss_after_mib": round(rss_mib(), 2),
        "rss_delta_mib": round(rss_mib() - rss_before, 2),
        "validation_total_seconds": round(time.perf_counter() - process_started, 3),
        "database_unchanged": db_before == (DB_PATH.stat().st_size, DB_PATH.stat().st_mtime_ns),
        "sample_unchanged": sample_mtime == semantic_service.sample_path.stat().st_mtime_ns,
        "embeddings_unchanged": embedding_mtime == semantic_service.embedding_path.stat().st_mtime_ns,
        "human_ratings_filled": False,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"evaluation={EVALUATION_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
