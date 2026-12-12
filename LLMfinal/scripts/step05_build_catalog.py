#!/usr/bin/env python
"""Build the STEP 5 service catalog from the Suno JSONL.Zstandard archive.

The source is read-only and streamed once. SQLite performs ID-level aggregation,
metadata selection, popularity range preservation, and state-conflict detection.
No audio URL is requested and no audio data is downloaded or analyzed.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import zstandard as zstd


EXPECTED_STEP04_RECORDS = 659_788
EXPECTED_STEP04_UNIQUE_IDS = 467_079
EXPECTED_STEP04_CANDIDATES = 414_737
EXPECTED_STEP04_SELECTED_KOREAN = 9_170
SELECTION_POLICY = "step04_metadata_completeness_v1"
PERMISSION_STATUS = "unverified"
CORE_FIELDS = ("title", "tags", "source_prompt", "audio_url")
HANGUL_RE = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")
KOREAN_LABEL_RE = re.compile(
    r"(?<![a-z])(korean|korea|k[- ]?pop)(?![a-z])", re.IGNORECASE
)
TAG_SPLIT_RE = re.compile(r"[,;|\n]+")


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return value == [] or value == {}


def text_or_none(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def number_or_none(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def rank_number(value: Any) -> int:
    number = number_or_none(value)
    return int(number) if number is not None else 0


def bool_or_none(value: Any) -> int | None:
    if value is True:
        return 1
    if value is False:
        return 0
    return None


def record_parts(record: dict[str, Any]) -> dict[str, Any]:
    meta_value = record.get("metadata")
    meta = meta_value if isinstance(meta_value, dict) else {}
    return {
        "title": text_or_none(record.get("title")),
        "creator_id": text_or_none(record.get("user_id")),
        "creator_name": text_or_none(record.get("display_name")),
        "creator_handle": text_or_none(record.get("handle")),
        "tags": text_or_none(meta.get("tags")),
        "description": text_or_none(meta.get("gpt_description_prompt")),
        "source_prompt": text_or_none(meta.get("prompt")),
        "duration": number_or_none(meta.get("duration")),
        "created_at": text_or_none(record.get("created_at")),
        "audio_url": text_or_none(record.get("audio_url")),
        "is_public": bool_or_none(record.get("is_public")),
        "is_trashed": bool_or_none(record.get("is_trashed")),
        "status": text_or_none(record.get("status")),
    }


def selection_quality(record: dict[str, Any], parts: dict[str, Any]) -> int:
    core_present = sum(not is_missing(parts[field]) for field in CORE_FIELDS)
    state_score = (
        int(record.get("is_public") is True)
        + int(record.get("is_trashed") is False)
        + int(record.get("status") == "complete")
    )
    extras = int(not is_missing(parts["description"])) + int(
        not is_missing(parts["duration"])
    )
    return core_present * 100 + state_score * 10 + extras


def is_service_candidate(record: dict[str, Any], parts: dict[str, Any]) -> bool:
    return (
        not is_missing(record.get("id"))
        and record.get("is_public") is True
        and record.get("is_trashed") is False
        and record.get("status") == "complete"
        and all(not is_missing(parts[field]) for field in CORE_FIELDS)
    )


def korean_candidate(parts: dict[str, Any]) -> tuple[int, str | None]:
    field_map = {
        "title": parts["title"],
        "tags": parts["tags"],
        "prompt": parts["source_prompt"],
        "description": parts["description"],
    }
    hangul_fields = [
        name
        for name, value in field_map.items()
        if isinstance(value, str) and HANGUL_RE.search(value)
    ]
    label_fields = [
        name
        for name, value in field_map.items()
        if isinstance(value, str) and KOREAN_LABEL_RE.search(value)
    ]
    reasons = []
    if hangul_fields:
        reasons.append("hangul:" + ",".join(hangul_fields))
    if label_fields:
        reasons.append("korean_label:" + ",".join(label_fields))
    return int(bool(reasons)), "; ".join(reasons) or None


def normalized_tags(value: str | None) -> set[str]:
    if not value:
        return set()
    result = set()
    for part in TAG_SPLIT_RE.split(value):
        tag = " ".join(part.casefold().strip().split())
        if tag and len(tag) <= 100:
            result.add(tag)
    return result


def iter_jsonl_zst(
    path: Path, counters: Counter[str], examples: list[str]
) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open("rb") as source:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(source, read_across_frames=True) as reader:
            buffered = io.BufferedReader(reader, buffer_size=1024 * 1024)
            for line_number, raw_line in enumerate(buffered, start=1):
                counters["physical_lines"] += 1
                if not raw_line.strip():
                    counters["blank_lines"] += 1
                    continue
                try:
                    value = json.loads(raw_line.decode("utf-8"))
                except UnicodeDecodeError as exc:
                    counters["utf8_errors"] += 1
                    if len(examples) < 5:
                        examples.append(f"line {line_number}: UTF-8: {exc}")
                    continue
                except json.JSONDecodeError as exc:
                    counters["json_errors"] += 1
                    if len(examples) < 5:
                        examples.append(f"line {line_number}: JSON: {exc}")
                    continue
                if not isinstance(value, dict):
                    counters["non_object_records"] += 1
                    continue
                counters["valid_records"] += 1
                yield line_number, value


def create_work_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA auto_vacuum = FULL;
        PRAGMA foreign_keys = ON;
        PRAGMA journal_mode = DELETE;
        PRAGMA synchronous = NORMAL;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -131072;

        CREATE TABLE catalog_work (
            song_id TEXT PRIMARY KEY,
            title TEXT,
            creator_id TEXT,
            creator_name TEXT,
            creator_handle TEXT,
            tags TEXT,
            description TEXT,
            source_prompt TEXT,
            duration REAL,
            created_at TEXT,
            audio_url TEXT,
            ko_candidate INTEGER NOT NULL,
            ko_candidate_reason TEXT,
            metadata_selection_policy TEXT NOT NULL,
            permission_status TEXT NOT NULL,
            selected_candidate INTEGER NOT NULL,
            selected_quality INTEGER NOT NULL,
            selection_play INTEGER NOT NULL,
            selection_upvote INTEGER NOT NULL,
            is_public_selected INTEGER,
            is_trashed_selected INTEGER,
            status_selected TEXT,
            first_is_public INTEGER,
            first_is_trashed INTEGER,
            first_status TEXT,
            public_conflict INTEGER NOT NULL DEFAULT 0,
            trashed_conflict INTEGER NOT NULL DEFAULT 0,
            status_conflict INTEGER NOT NULL DEFAULT 0,
            play_count_min INTEGER,
            play_count_max INTEGER,
            upvote_count_min INTEGER,
            upvote_count_max INTEGER,
            source_record_count INTEGER NOT NULL DEFAULT 1
        ) WITHOUT ROWID;
        """
    )


SELECTED_COLUMNS = [
    "title",
    "creator_id",
    "creator_name",
    "creator_handle",
    "tags",
    "description",
    "source_prompt",
    "duration",
    "created_at",
    "audio_url",
    "ko_candidate",
    "ko_candidate_reason",
    "metadata_selection_policy",
    "permission_status",
    "selected_candidate",
    "selected_quality",
    "selection_play",
    "selection_upvote",
    "is_public_selected",
    "is_trashed_selected",
    "status_selected",
]


def build_upsert_sql() -> str:
    columns = [
        "song_id",
        *SELECTED_COLUMNS,
        "first_is_public",
        "first_is_trashed",
        "first_status",
        "public_conflict",
        "trashed_conflict",
        "status_conflict",
        "play_count_min",
        "play_count_max",
        "upvote_count_min",
        "upvote_count_max",
        "source_record_count",
    ]
    placeholders = ",".join("?" for _ in columns)
    better = """(
        excluded.selected_quality > catalog_work.selected_quality OR
        (excluded.selected_quality = catalog_work.selected_quality AND
         excluded.selection_play > catalog_work.selection_play) OR
        (excluded.selected_quality = catalog_work.selected_quality AND
         excluded.selection_play = catalog_work.selection_play AND
         excluded.selection_upvote > catalog_work.selection_upvote)
    )"""
    updates = [
        f"{column} = CASE WHEN {better} THEN excluded.{column} ELSE catalog_work.{column} END"
        for column in SELECTED_COLUMNS
    ]
    updates.extend(
        [
            "public_conflict = catalog_work.public_conflict OR NOT (catalog_work.first_is_public IS excluded.first_is_public)",
            "trashed_conflict = catalog_work.trashed_conflict OR NOT (catalog_work.first_is_trashed IS excluded.first_is_trashed)",
            "status_conflict = catalog_work.status_conflict OR NOT (catalog_work.first_status IS excluded.first_status)",
            "play_count_min = CASE WHEN catalog_work.play_count_min IS NULL THEN excluded.play_count_min WHEN excluded.play_count_min IS NULL THEN catalog_work.play_count_min ELSE MIN(catalog_work.play_count_min, excluded.play_count_min) END",
            "play_count_max = CASE WHEN catalog_work.play_count_max IS NULL THEN excluded.play_count_max WHEN excluded.play_count_max IS NULL THEN catalog_work.play_count_max ELSE MAX(catalog_work.play_count_max, excluded.play_count_max) END",
            "upvote_count_min = CASE WHEN catalog_work.upvote_count_min IS NULL THEN excluded.upvote_count_min WHEN excluded.upvote_count_min IS NULL THEN catalog_work.upvote_count_min ELSE MIN(catalog_work.upvote_count_min, excluded.upvote_count_min) END",
            "upvote_count_max = CASE WHEN catalog_work.upvote_count_max IS NULL THEN excluded.upvote_count_max WHEN excluded.upvote_count_max IS NULL THEN catalog_work.upvote_count_max ELSE MAX(catalog_work.upvote_count_max, excluded.upvote_count_max) END",
            "source_record_count = catalog_work.source_record_count + 1",
        ]
    )
    return f"""
        INSERT INTO catalog_work ({','.join(columns)})
        VALUES ({placeholders})
        ON CONFLICT(song_id) DO UPDATE SET {','.join(updates)}
    """


def row_for_record(record: dict[str, Any]) -> tuple[Any, ...] | None:
    song_id = text_or_none(record.get("id"))
    if song_id is None:
        return None
    parts = record_parts(record)
    quality = selection_quality(record, parts)
    candidate = int(is_service_candidate(record, parts))
    ko_flag, ko_reason = korean_candidate(parts)
    play = number_or_none(record.get("play_count"))
    upvote = number_or_none(record.get("upvote_count"))
    play_int = int(play) if play is not None else None
    upvote_int = int(upvote) if upvote is not None else None
    selected_values = [
        parts["title"],
        parts["creator_id"],
        parts["creator_name"],
        parts["creator_handle"],
        parts["tags"],
        parts["description"],
        parts["source_prompt"],
        parts["duration"],
        parts["created_at"],
        parts["audio_url"],
        ko_flag,
        ko_reason,
        SELECTION_POLICY,
        PERMISSION_STATUS,
        candidate,
        quality,
        rank_number(record.get("play_count")),
        rank_number(record.get("upvote_count")),
        parts["is_public"],
        parts["is_trashed"],
        parts["status"],
    ]
    return (
        song_id,
        *selected_values,
        parts["is_public"],
        parts["is_trashed"],
        parts["status"],
        0,
        0,
        0,
        play_int,
        play_int,
        upvote_int,
        upvote_int,
        1,
    )


def stream_into_work(
    connection: sqlite3.Connection, source: Path, batch_size: int
) -> tuple[Counter[str], list[str], float]:
    counters: Counter[str] = Counter()
    examples: list[str] = []
    sql = build_upsert_sql()
    batch: list[tuple[Any, ...]] = []
    started = time.monotonic()
    for _, record in iter_jsonl_zst(source, counters, examples):
        row = row_for_record(record)
        if row is None:
            counters["missing_id_records"] += 1
            continue
        batch.append(row)
        if len(batch) >= batch_size:
            connection.executemany(sql, batch)
            connection.commit()
            batch.clear()
            if counters["valid_records"] % 100_000 < batch_size:
                print(
                    f"      {counters['valid_records']:,}개 레코드 처리",
                    flush=True,
                )
    if batch:
        connection.executemany(sql, batch)
        connection.commit()
    return counters, examples, time.monotonic() - started


def materialize_catalog(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE songs (
            song_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            creator_id TEXT,
            creator_name TEXT,
            creator_handle TEXT,
            tags TEXT NOT NULL,
            description TEXT,
            source_prompt TEXT NOT NULL,
            duration REAL,
            created_at TEXT,
            play_count_min INTEGER,
            play_count_max INTEGER,
            upvote_count_min INTEGER,
            upvote_count_max INTEGER,
            audio_url TEXT NOT NULL,
            ko_candidate INTEGER NOT NULL CHECK (ko_candidate IN (0, 1)),
            ko_candidate_reason TEXT,
            metadata_selection_policy TEXT NOT NULL,
            state_conflict INTEGER NOT NULL CHECK (state_conflict IN (0, 1)),
            public_conflict INTEGER NOT NULL CHECK (public_conflict IN (0, 1)),
            trashed_conflict INTEGER NOT NULL CHECK (trashed_conflict IN (0, 1)),
            status_conflict INTEGER NOT NULL CHECK (status_conflict IN (0, 1)),
            permission_status TEXT NOT NULL DEFAULT 'unverified',
            is_public_selected INTEGER,
            is_trashed_selected INTEGER,
            status_selected TEXT,
            source_record_count INTEGER NOT NULL
        ) WITHOUT ROWID;

        INSERT INTO songs
        SELECT
            song_id, title, creator_id, creator_name, creator_handle, tags,
            description, source_prompt, duration, created_at,
            play_count_min, play_count_max, upvote_count_min, upvote_count_max,
            audio_url, ko_candidate, ko_candidate_reason,
            metadata_selection_policy,
            (public_conflict OR trashed_conflict OR status_conflict),
            public_conflict, trashed_conflict, status_conflict,
            permission_status, is_public_selected, is_trashed_selected,
            status_selected, source_record_count
        FROM catalog_work
        WHERE selected_candidate = 1;

        DROP TABLE catalog_work;

        CREATE INDEX idx_songs_creator_id ON songs(creator_id, song_id);
        CREATE INDEX idx_songs_creator_handle ON songs(creator_handle, song_id);
        CREATE INDEX idx_songs_ko_candidate ON songs(ko_candidate, song_id);
        CREATE INDEX idx_songs_state_conflict ON songs(state_conflict, song_id);
        CREATE INDEX idx_songs_created_at ON songs(created_at);
        CREATE INDEX idx_songs_popularity
            ON songs(play_count_max DESC, upvote_count_max DESC);
        CREATE INDEX idx_songs_title ON songs(title);

        CREATE TABLE song_tags (
            song_id TEXT NOT NULL REFERENCES songs(song_id) ON DELETE CASCADE,
            tag TEXT NOT NULL,
            PRIMARY KEY (song_id, tag)
        ) WITHOUT ROWID;

        CREATE TABLE catalog_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) WITHOUT ROWID;
        """
    )
    connection.commit()


def populate_tags(connection: sqlite3.Connection, batch_size: int = 20_000) -> int:
    read_cursor = connection.execute("SELECT song_id, tags FROM songs")
    insert_cursor = connection.cursor()
    batch: list[tuple[str, str]] = []
    inserted = 0
    for song_id, tags in read_cursor:
        for tag in normalized_tags(tags):
            batch.append((song_id, tag))
        if len(batch) >= batch_size:
            insert_cursor.executemany(
                "INSERT OR IGNORE INTO song_tags(song_id, tag) VALUES (?, ?)", batch
            )
            inserted += len(batch)
            connection.commit()
            batch.clear()
    if batch:
        insert_cursor.executemany(
            "INSERT OR IGNORE INTO song_tags(song_id, tag) VALUES (?, ?)", batch
        )
        inserted += len(batch)
        connection.commit()
    connection.execute("CREATE INDEX idx_song_tags_tag ON song_tags(tag, song_id)")
    connection.commit()
    return inserted


def scalar(connection: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> Any:
    return connection.execute(sql, params).fetchone()[0]


def collect_validation(
    connection: sqlite3.Connection,
    source_counters: Counter[str],
    elapsed_seconds: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    result["integrity_check"] = scalar(connection, "PRAGMA integrity_check")
    result["foreign_key_errors"] = len(
        connection.execute("PRAGMA foreign_key_check").fetchall()
    )
    result["catalog_count"] = scalar(connection, "SELECT COUNT(*) FROM songs")
    result["distinct_song_ids"] = scalar(
        connection, "SELECT COUNT(DISTINCT song_id) FROM songs"
    )
    result["duplicate_ids"] = scalar(
        connection,
        "SELECT COUNT(*) FROM (SELECT song_id FROM songs GROUP BY song_id HAVING COUNT(*) > 1)",
    )
    result["korean_count"] = scalar(
        connection, "SELECT COUNT(*) FROM songs WHERE ko_candidate = 1"
    )
    result["state_conflicts"] = scalar(
        connection, "SELECT COUNT(*) FROM songs WHERE state_conflict = 1"
    )
    result["public_conflicts"] = scalar(
        connection, "SELECT COUNT(*) FROM songs WHERE public_conflict = 1"
    )
    result["trashed_conflicts"] = scalar(
        connection, "SELECT COUNT(*) FROM songs WHERE trashed_conflict = 1"
    )
    result["status_conflicts"] = scalar(
        connection, "SELECT COUNT(*) FROM songs WHERE status_conflict = 1"
    )
    result["permission_unverified"] = scalar(
        connection,
        "SELECT COUNT(*) FROM songs WHERE permission_status = 'unverified'",
    )
    result["popularity_invalid"] = scalar(
        connection,
        """SELECT COUNT(*) FROM songs
           WHERE play_count_min > play_count_max
              OR upvote_count_min > upvote_count_max""",
    )
    result["play_range_changed"] = scalar(
        connection,
        "SELECT COUNT(*) FROM songs WHERE play_count_min < play_count_max",
    )
    result["upvote_range_changed"] = scalar(
        connection,
        "SELECT COUNT(*) FROM songs WHERE upvote_count_min < upvote_count_max",
    )
    result["missing"] = {}
    for column in (
        "title",
        "creator_id",
        "creator_name",
        "creator_handle",
        "tags",
        "description",
        "source_prompt",
        "duration",
        "created_at",
        "play_count_min",
        "play_count_max",
        "upvote_count_min",
        "upvote_count_max",
        "audio_url",
        "ko_candidate_reason",
    ):
        result["missing"][column] = scalar(
            connection,
            f"SELECT COUNT(*) FROM songs WHERE {column} IS NULL OR TRIM(CAST({column} AS TEXT)) = ''",
        )

    top_tag_row = connection.execute(
        "SELECT tag, COUNT(*) AS n FROM song_tags GROUP BY tag ORDER BY n DESC, tag LIMIT 1"
    ).fetchone()
    result["test_tag"] = top_tag_row[0]
    result["test_tag_count"] = top_tag_row[1]
    result["tag_examples"] = connection.execute(
        """SELECT s.song_id, s.title FROM song_tags st
           JOIN songs s ON s.song_id = st.song_id
           WHERE st.tag = ? ORDER BY s.song_id LIMIT 5""",
        (result["test_tag"],),
    ).fetchall()
    creator_row = connection.execute(
        """SELECT creator_id, COUNT(*) AS n FROM songs
           WHERE creator_id IS NOT NULL
           GROUP BY creator_id ORDER BY n DESC, creator_id LIMIT 1"""
    ).fetchone()
    result["test_creator_id"] = creator_row[0]
    result["test_creator_count"] = creator_row[1]
    result["creator_examples"] = connection.execute(
        """SELECT song_id, title FROM songs
           WHERE creator_id = ? ORDER BY song_id LIMIT 5""",
        (result["test_creator_id"],),
    ).fetchall()
    result["tag_query_plan"] = " | ".join(
        row[3]
        for row in connection.execute(
            """EXPLAIN QUERY PLAN SELECT s.song_id FROM song_tags st
               JOIN songs s ON s.song_id = st.song_id WHERE st.tag = ?""",
            (result["test_tag"],),
        )
    )
    result["creator_query_plan"] = " | ".join(
        row[3]
        for row in connection.execute(
            "EXPLAIN QUERY PLAN SELECT song_id FROM songs WHERE creator_id = ?",
            (result["test_creator_id"],),
        )
    )
    result["source_records"] = source_counters["valid_records"]
    result["source_unique_ids"] = result["catalog_count"] + scalar(
        connection,
        "SELECT CAST(value AS INTEGER) FROM catalog_meta WHERE key = 'excluded_unique_ids'",
    )
    result["elapsed_seconds"] = elapsed_seconds
    return result


def store_meta(
    connection: sqlite3.Connection,
    counters: Counter[str],
    unique_ids: int,
    candidate_count: int,
    excluded_count: int,
    tag_rows: int,
    elapsed_seconds: float,
) -> None:
    values = {
        "schema_version": "step05_v1",
        "source_valid_records": str(counters["valid_records"]),
        "source_unique_ids": str(unique_ids),
        "catalog_candidate_count": str(candidate_count),
        "excluded_unique_ids": str(excluded_count),
        "normalized_tag_rows": str(tag_rows),
        "metadata_selection_policy": SELECTION_POLICY,
        "permission_default": PERMISSION_STATUS,
        "source_stream_elapsed_seconds": f"{elapsed_seconds:.3f}",
        "audio_access_performed": "false",
    }
    connection.executemany(
        "INSERT INTO catalog_meta(key, value) VALUES (?, ?)", values.items()
    )
    connection.commit()


def markdown_examples(rows: list[tuple[str, str]]) -> str:
    return "\n".join(
        f"| `{song_id}` | {title.replace('|', '｜')} |" for song_id, title in rows
    )


def build_report(
    source: Path,
    database: Path,
    counters: Counter[str],
    validation: dict[str, Any],
    unique_ids: int,
    excluded_count: int,
    tag_rows: int,
    database_bytes: int,
) -> str:
    catalog_count = validation["catalog_count"]
    difference = catalog_count - EXPECTED_STEP04_CANDIDATES
    difference_reason = (
        "차이 없음. STEP 4와 동일한 선택 점수와 후보 조건을 적용했다."
        if difference == 0
        else "차이가 발생했다. 파싱 오류, 후보 조건, 동점 처리 또는 원본 변경 여부를 재검토해야 한다. 숫자를 임의 조정하지 않았다."
    )
    missing_rows = "\n".join(
        f"| `{column}` | {count:,} | {100 * count / catalog_count:.2f}% |"
        for column, count in validation["missing"].items()
    )
    return f"""# STEP 5 — 서비스용 음악 카탈로그 구축 보고서

## 실행 결과

| 항목 | 실제 측정값 |
|---|---:|
| 원본 정상 레코드 | {counters['valid_records']:,} |
| UTF-8 디코딩 오류 | {counters['utf8_errors']:,} |
| JSON 파싱 오류 | {counters['json_errors']:,} |
| JSON 객체가 아닌 레코드 | {counters['non_object_records']:,} |
| 빈 줄 | {counters['blank_lines']:,} |
| 원본 고유 곡 ID | {unique_ids:,} |
| 서비스 카탈로그 곡 | {catalog_count:,} |
| 후보 조건 미충족으로 제외된 고유 ID | {excluded_count:,} |
| STEP 4 후보곡과 차이 | {difference:+,} |
| 한국어 후보곡 | {validation['korean_count']:,} |
| 상태 충돌 곡 | {validation['state_conflicts']:,} |
| 정규화 태그 연결 행 | {tag_rows:,} |
| SQLite 파일 크기 | {database_bytes:,} bytes ({database_bytes / 1024 / 1024:.2f} MiB) |
| SQLite 무결성 검사 | `{validation['integrity_check']}` |
| 외래키 오류 | {validation['foreign_key_errors']:,} |

{difference_reason}

## 입력·출력과 안전 조치

- 입력: `{source.as_posix()}`
- 출력: `{database.as_posix()}`
- 원본은 `zstandard` 스트리밍으로 한 번 읽었으며 수정·이동·삭제하지 않았다.
- 외부 API, 서버, GPU, 오디오 URL에 접속하지 않았다.
- 음원을 다운로드·재생·분석하지 않았다.
- `permission_status`는 전 곡 `unverified`이며, URL 문자열 존재를 사용 권한으로 해석하지 않는다.
- 빌드 중에는 완성 전용 `.building` SQLite 파일을 사용하고, 검증 완료 후 결과 경로로 교체한다.

### 재실행

기존 결과를 덮어쓰려면 명시적으로 `--force`가 필요하다.

```powershell
python scripts/step05_build_catalog.py --force
```

## 데이터베이스 구조

### `songs`

ID당 한 행인 서비스 후보곡 테이블이다. `song_id`가 기본키이므로 중복을 허용하지 않는다.

- 콘텐츠: `title`, `tags`, `description`, `source_prompt`, `duration`, `created_at`, `audio_url`
- 창작자: `creator_id`, `creator_name`, `creator_handle`
- 인기 범위: `play_count_min/max`, `upvote_count_min/max`
- 한국어 단서: `ko_candidate`, `ko_candidate_reason`
- 감사 정보: `metadata_selection_policy`, `source_record_count`
- 상태 검증: `state_conflict`, `public_conflict`, `trashed_conflict`, `status_conflict`
- 권한: `permission_status`

`description`은 `metadata.gpt_description_prompt`, `source_prompt`는 가사나 생성 지시문이 섞인 `metadata.prompt`다. 두 값을 합치지 않았다.

### `song_tags`

쉼표·세미콜론·세로줄·줄바꿈으로 분리한 소문자 태그를 저장한다. `(song_id, tag)`가 기본키이고 `(tag, song_id)` 인덱스로 장르·태그 검색을 지원한다.

### `catalog_meta`

원본 행 수, 전체 고유 ID, 제외 ID, 선택 정책, 권한 기본값과 빌드 정보를 저장한다.

## 중복 제거 방법

1. ID별 모든 레코드를 SQLite에서 집계했다.
2. 핵심 필드 4개 보유 수 → 공개·미삭제·완료 상태 → 설명·길이 존재 → 재생수 → 좋아요 수 순으로 콘텐츠 행을 선택했다.
3. 동점이면 먼저 등장한 행을 유지했다.
4. 인기도는 선택 행과 무관하게 모든 기록의 최소·최대값을 보존했다.
5. `is_public`, `is_trashed`, `status` 중 하나라도 ID 내부에서 달라지면 해당 충돌 플래그를 설정했다.
6. 최신 수집 시각이 없으므로 어떤 행도 최신본이라고 표시하지 않았다.

## 검증 결과

| 검증 항목 | 결과 |
|---|---:|
| DB 생성 및 무결성 | `{validation['integrity_check']}` |
| 저장 곡 수 | {catalog_count:,} |
| 서로 다른 song_id | {validation['distinct_song_ids']:,} |
| 중복 song_id | {validation['duplicate_ids']:,} |
| 한국어 후보곡 | {validation['korean_count']:,} |
| 권한 미검증 곡 | {validation['permission_unverified']:,} |
| 인기도 최소값 > 최대값 오류 | {validation['popularity_invalid']:,} |
| 재생수 범위가 실제 변한 곡 | {validation['play_range_changed']:,} |
| 좋아요 범위가 실제 변한 곡 | {validation['upvote_range_changed']:,} |
| 공개 여부 충돌 | {validation['public_conflicts']:,} |
| 삭제 여부 충돌 | {validation['trashed_conflicts']:,} |
| 상태값 충돌 | {validation['status_conflicts']:,} |

STEP 4의 메타데이터 완전성 정책에서 한국어 후보는 전체 고유 ID 기준 {EXPECTED_STEP04_SELECTED_KOREAN:,}곡이었다. 이번 DB는 서비스 후보 조건까지 통과한 곡만 저장하므로 {validation['korean_count']:,}곡이며, 차이 {EXPECTED_STEP04_SELECTED_KOREAN - validation['korean_count']:,}곡은 서비스 후보 조건 미충족 ID다.

### 주요 컬럼 결측

| 컬럼 | 결측 건수 | 결측률 |
|---|---:|---:|
{missing_rows}

후보 조건에 포함된 제목·태그·원본 프롬프트·오디오 URL은 결측이 없어야 한다. 설명과 길이 등은 후보 조건이 아니므로 결측이 존재할 수 있다.
`ko_candidate_reason`은 `ko_candidate=0`이면 의도적으로 비어 있다. `ko_candidate=1`이면서 근거가 비어 있는 행은 0건이다.

## 검색 테스트

### 태그 검색

- 검색어: `{validation['test_tag']}`
- 정확히 일치한 곡: {validation['test_tag_count']:,}개
- 실행 계획: `{validation['tag_query_plan']}`

| song_id | 제목 예시 |
|---|---|
{markdown_examples(validation['tag_examples'])}

### 창작자 검색

- 검색한 creator_id: `{validation['test_creator_id']}`
- 해당 창작자의 곡: {validation['test_creator_count']:,}개
- 실행 계획: `{validation['creator_query_plan']}`

| song_id | 제목 예시 |
|---|---|
{markdown_examples(validation['creator_examples'])}

## 서비스 기능과 연결

- 개인 추천: `song_tags`, 설명, 원본 프롬프트를 콘텐츠 특징으로 사용하고 `permission_status='unverified'`인 동안 실제 재생 기능과 분리한다.
- 숨은 명곡 차트: `play_count_min/max`, `upvote_count_min/max`로 점수의 불확실성 범위를 표현한다. 임의의 최신값을 사용하지 않는다.
- 블라인드 배틀: 제목·창작자·인기도를 UI에서 가리고 태그·길이가 비슷한 후보를 매칭할 수 있다. 실제 오디오 사용은 권한 확인 후에만 가능하다.
- FastAPI: 읽기 전용 SQLite 연결로 `songs` 기본키 조회, `song_tags` 조인, 창작자·한국어·인기도 인덱스를 사용할 수 있다.

## 확인된 사실

- 위 숫자는 생성된 SQLite에 직접 질의해 얻었다.
- `song_id` 기본키와 무결성 검사를 통과했으며 중복 ID가 없다.
- 인기도 범위와 상태 충돌은 원본의 모든 동일 ID 레코드에서 집계했다.
- 모든 권한 상태는 `unverified`다.

## 추정 및 미확인

- `created_at`은 곡 생성 시각으로 보이지만 공식 스키마를 확인하지 않았다.
- 원본 레코드의 수집 순서와 최신 스냅샷은 알 수 없다.
- 한국어 후보는 텍스트 휴리스틱이며 실제 가창 언어를 확정하지 않는다.
- 오디오 URL의 접근 가능성, 안정성, 재생·배포·AI 분석 권한은 확인하지 않았다.
- 공개·상태 충돌 곡은 실제 서비스 노출 전에 별도 검증이 필요하다.

## 다음 단계 권고

1. 권한 확인 절차와 `permission_status` 갱신 규칙을 먼저 정의한다.
2. 추천·차트 실험은 오디오가 아니라 태그·텍스트·인기도 범위에서 시작한다.
3. API는 기본적으로 `state_conflict=0` 조건을 적용하고 충돌 곡을 관리자 검토 대상으로 분리한다.
4. 카탈로그 재빌드 시 원본 해시 또는 데이터 버전을 함께 기록하는 방안을 추가한다.
5. SQLite 파일과 원본 데이터는 GitHub에 포함하지 않는다.
"""


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=root / "data" / "raw" / "suno.jsonl.zst"
    )
    parser.add_argument(
        "--database", type=Path, default=root / "data" / "processed" / "suno_catalog.sqlite"
    )
    parser.add_argument(
        "--report", type=Path, default=root / "reports" / "step05_catalog_build.md"
    )
    parser.add_argument("--batch-size", type=int, default=5_000)
    parser.add_argument(
        "--force", action="store_true", help="replace an existing output database"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.input.resolve()
    database = args.database.resolve()
    report = args.report.resolve()
    building = database.with_suffix(database.suffix + ".building")
    if not source.is_file():
        print(f"원본 파일을 찾을 수 없습니다: {source}", file=sys.stderr)
        return 2
    if args.batch_size < 1:
        print("--batch-size는 1 이상이어야 합니다.", file=sys.stderr)
        return 2
    if database.exists() and not args.force:
        print(f"결과 DB가 이미 존재합니다. 교체하려면 --force를 사용하세요: {database}", file=sys.stderr)
        return 2
    if building.exists():
        if not args.force:
            print(f"미완성 빌드 파일이 있습니다. 확인 후 --force를 사용하세요: {building}", file=sys.stderr)
            return 2
        building.unlink()

    database.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    print(f"[1/5] 원본 스트리밍 및 ID별 집계: {source}", flush=True)
    connection = sqlite3.connect(building)
    try:
        create_work_schema(connection)
        counters, error_examples, stream_seconds = stream_into_work(
            connection, source, args.batch_size
        )
        unique_ids = scalar(connection, "SELECT COUNT(*) FROM catalog_work")
        candidate_count = scalar(
            connection, "SELECT COUNT(*) FROM catalog_work WHERE selected_candidate = 1"
        )
        excluded_count = unique_ids - candidate_count
        print(
            f"[2/5] 최종 songs 테이블 생성: {candidate_count:,}곡 "
            f"(전체 고유 ID {unique_ids:,}개)",
            flush=True,
        )
        materialize_catalog(connection)
        print("[3/5] 정규화 태그 테이블과 검색 인덱스 생성", flush=True)
        tag_rows = populate_tags(connection)
        total_seconds = stream_seconds
        store_meta(
            connection,
            counters,
            unique_ids,
            candidate_count,
            excluded_count,
            tag_rows,
            total_seconds,
        )
        connection.execute("ANALYZE")
        connection.commit()
        print("[4/5] 무결성·중복·결측·검색 검증", flush=True)
        validation = collect_validation(connection, counters, total_seconds)
        if validation["integrity_check"] != "ok":
            raise RuntimeError(f"SQLite integrity_check 실패: {validation['integrity_check']}")
        if validation["foreign_key_errors"] != 0 or validation["duplicate_ids"] != 0:
            raise RuntimeError("외래키 또는 중복 ID 검증 실패")
        if validation["popularity_invalid"] != 0:
            raise RuntimeError("인기도 최소·최대 범위 검증 실패")
        connection.close()
        connection = None

        if database.exists():
            database.unlink()
        os.replace(building, database)
        database_bytes = database.stat().st_size
        report_text = build_report(
            source,
            database,
            counters,
            validation,
            unique_ids,
            excluded_count,
            tag_rows,
            database_bytes,
        )
        report_temp = report.with_suffix(report.suffix + ".building")
        report_temp.write_text(report_text, encoding="utf-8")
        os.replace(report_temp, report)
    finally:
        if connection is not None:
            connection.close()

    print(f"[5/5] 완료: {database}", flush=True)
    print("\n=== STEP 5 핵심 결과 ===")
    print(f"원본 정상 레코드: {counters['valid_records']:,}건")
    print(f"원본 고유 ID: {unique_ids:,}개")
    print(f"서비스 카탈로그: {validation['catalog_count']:,}곡")
    print(f"STEP 4 후보곡과 차이: {validation['catalog_count'] - EXPECTED_STEP04_CANDIDATES:+,}")
    print(f"중복 song_id: {validation['duplicate_ids']:,}건")
    print(f"한국어 후보곡: {validation['korean_count']:,}곡")
    print(f"상태 충돌: {validation['state_conflicts']:,}곡")
    print(f"DB 크기: {database.stat().st_size / 1024 / 1024:.2f} MiB")
    print(f"보고서: {report}")
    print("미확인: 오디오 URL 접근성 및 재생·배포·AI 분석 권한")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
