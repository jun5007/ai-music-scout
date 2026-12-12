"""Build a compact FTS5 sidecar for title, creator, and tag search.

The STEP 5 catalog is opened in immutable read-only mode. The sidecar contains
only searchable metadata and never stores audio URLs or source prompts.
"""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TAG_SPLIT_RE = re.compile(r"[,;|\n]+")


def normalized_tags(value: str | None) -> set[str]:
    if not value:
        return set()
    result = set()
    for part in TAG_SPLIT_RE.split(value):
        tag = " ".join(part.casefold().strip().split())
        if tag and len(tag) <= 100:
            result.add(tag)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=ROOT / "data" / "processed" / "suno_catalog.sqlite",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "processed" / "suno_search.sqlite",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--batch-size", type=int, default=5_000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    catalog = args.catalog.resolve()
    output = args.output.resolve()
    building = output.with_suffix(output.suffix + ".building")
    if not catalog.is_file():
        raise SystemExit(f"카탈로그를 찾을 수 없습니다: {catalog}")
    if output.exists() and not args.force:
        raise SystemExit(f"검색 인덱스가 이미 있습니다. 교체하려면 --force: {output}")
    if building.exists():
        if not args.force:
            raise SystemExit(f"미완성 빌드 파일이 있습니다: {building}")
        building.unlink()

    output.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(
        f"file:{catalog.as_posix()}?mode=ro&immutable=1", uri=True
    )
    source.execute("PRAGMA query_only = ON")
    target = sqlite3.connect(building)
    target.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
        CREATE VIRTUAL TABLE song_search USING fts5(
            song_id UNINDEXED,
            title,
            creator_name,
            creator_handle,
            tags,
            tokenize = 'unicode61 remove_diacritics 2'
        );
        CREATE TABLE search_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE tag_sort (
            tag TEXT NOT NULL,
            song_id TEXT NOT NULL,
            ko_candidate INTEGER NOT NULL,
            play_count_max INTEGER NOT NULL,
            upvote_count_max INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (tag, song_id)
        ) WITHOUT ROWID;
        """
    )

    started = time.perf_counter()
    cursor = source.execute(
        """SELECT song_id, title, creator_name, creator_handle, tags,
                  ko_candidate, play_count_max, upvote_count_max, created_at,
                  state_conflict
           FROM songs"""
    )
    insert_sql = "INSERT INTO song_search VALUES (?, ?, ?, ?, ?)"
    tag_insert_sql = "INSERT OR IGNORE INTO tag_sort VALUES (?, ?, ?, ?, ?, ?)"
    batch = []
    tag_batch = []
    inserted = 0
    for row in cursor:
        batch.append(row[:5])
        if row[9] == 0:
            tag_batch.extend(
                (tag, row[0], row[5], row[6], row[7], row[8])
                for tag in normalized_tags(row[4])
            )
        if len(batch) >= args.batch_size:
            target.executemany(insert_sql, batch)
            target.executemany(tag_insert_sql, tag_batch)
            inserted += len(batch)
            batch.clear()
            tag_batch.clear()
            if inserted % 100_000 == 0:
                print(f"{inserted:,}곡 색인", flush=True)
    if batch:
        target.executemany(insert_sql, batch)
        target.executemany(tag_insert_sql, tag_batch)
        inserted += len(batch)
    target.execute("INSERT INTO song_search(song_search) VALUES ('optimize')")
    print("태그 정렬 인덱스 생성", flush=True)
    target.executescript(
        """
        CREATE INDEX idx_tag_sort_play_desc
            ON tag_sort(tag, play_count_max DESC, upvote_count_max DESC, song_id);
        CREATE INDEX idx_tag_sort_play_asc
            ON tag_sort(tag, play_count_max ASC, upvote_count_max DESC, song_id);
        CREATE INDEX idx_tag_sort_likes_desc
            ON tag_sort(tag, upvote_count_max DESC, play_count_max DESC, song_id);
        CREATE INDEX idx_tag_sort_likes_asc
            ON tag_sort(tag, upvote_count_max ASC, play_count_max ASC, song_id);
        CREATE INDEX idx_tag_sort_newest
            ON tag_sort(tag, created_at DESC, song_id);
        """
    )
    tag_rows = target.execute("SELECT COUNT(*) FROM tag_sort").fetchone()[0]
    target.executemany(
        "INSERT INTO search_meta(key, value) VALUES (?, ?)",
        {
            "schema_version": "step08_fts_v1",
            "catalog_rows": str(inserted),
            "fields": "title,creator_name,creator_handle,tags",
            "tag_sort_rows": str(tag_rows),
        }.items(),
    )
    target.commit()
    count = target.execute("SELECT COUNT(*) FROM song_search").fetchone()[0]
    if count != inserted:
        raise RuntimeError(f"FTS 행 수 불일치: {count:,} != {inserted:,}")
    target.close()
    source.close()
    if output.exists():
        output.unlink()
    os.replace(building, output)
    print(
        f"완료: {inserted:,}곡, 태그 {tag_rows:,}행, "
        f"{output.stat().st_size / 1024 / 1024:.2f} MiB, "
        f"{time.perf_counter() - started:.1f}초",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
