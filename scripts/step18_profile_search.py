"""Read-only STEP 18 profiler for the keyword-search SQL path.

The catalog and FTS sidecar are opened through ``app.database._connect`` in
immutable/query-only mode.  This script never creates an index or changes data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.database import _connect, _fts_query


def timed_fetch(connection, sql: str, params: tuple[Any, ...]) -> tuple[float, list]:
    started = time.perf_counter()
    rows = connection.execute(sql, params).fetchall()
    return (time.perf_counter() - started) * 1_000, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="piano")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    fts = _fts_query(args.query)
    if not fts:
        raise SystemExit("검색 토큰이 없습니다.")

    count_sql = """
        SELECT COUNT(*)
        FROM songs s
        JOIN searchdb.song_search ON song_search.song_id = s.song_id
        WHERE s.state_conflict = 0 AND song_search MATCH ?
    """
    result_sql = """
        SELECT s.song_id
        FROM songs s
        JOIN searchdb.song_search ON song_search.song_id = s.song_id
        WHERE s.state_conflict = 0 AND song_search MATCH ?
        ORDER BY s.play_count_max DESC, s.upvote_count_max DESC, s.song_id ASC
        LIMIT 25
    """
    fts_ids_sql = """
        SELECT song_id FROM searchdb.song_search WHERE song_search MATCH ?
    """
    popularity_scan_sql = """
        SELECT song_id
        FROM songs INDEXED BY idx_songs_popularity
        WHERE state_conflict = 0
        ORDER BY play_count_max DESC, upvote_count_max DESC, song_id ASC
    """

    output: dict[str, Any] = {"query": args.query, "fts_query": fts, "runs": []}
    for index in range(max(1, args.runs)):
        connect_started = time.perf_counter()
        connection = _connect()
        connect_ms = (time.perf_counter() - connect_started) * 1_000
        try:
            if index == 0:
                output["catalog_indexes"] = [
                    dict(row) for row in connection.execute("PRAGMA index_list(songs)")
                ]
                output["query_plan"] = [
                    row[3]
                    for row in connection.execute(
                        "EXPLAIN QUERY PLAN " + result_sql, (fts,)
                    )
                ]
            count_ms, count_rows = timed_fetch(connection, count_sql, (fts,))
            result_ms, result_rows = timed_fetch(connection, result_sql, (fts,))
            fts_ids_ms, fts_rows = timed_fetch(connection, fts_ids_sql, (fts,))
            matching_ids = {row[0] for row in fts_rows}
            scan_started = time.perf_counter()
            ordered_ids = []
            scanned_rows = 0
            for row in connection.execute(popularity_scan_sql):
                scanned_rows += 1
                if row[0] in matching_ids:
                    ordered_ids.append(row[0])
                    if len(ordered_ids) == 25:
                        break
            popularity_scan_ms = (time.perf_counter() - scan_started) * 1_000
        finally:
            connection.close()
        output["runs"].append(
            {
                "run": index + 1,
                "connect_ms": round(connect_ms, 3),
                "diagnostic_count_ms": round(count_ms, 3),
                "matching_rows": int(count_rows[0][0]),
                "result_query_ms": round(result_ms, 3),
                "result_rows": len(result_rows),
                "fts_ids_ms": round(fts_ids_ms, 3),
                "popularity_scan_ms": round(popularity_scan_ms, 3),
                "popularity_scan_rows": scanned_rows,
                "same_top_25": ordered_ids == [row[0] for row in result_rows],
            }
        )

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
