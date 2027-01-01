"""Read-only SQLite queries for the AI Music Scout catalog."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "processed" / "suno_catalog.sqlite"
DB_PATH = Path(os.environ.get("AI_MUSIC_SCOUT_DB", DEFAULT_DB_PATH)).resolve()
DEFAULT_SEARCH_DB_PATH = PROJECT_ROOT / "data" / "processed" / "suno_search.sqlite"
SEARCH_DB_PATH = Path(
    os.environ.get("AI_MUSIC_SCOUT_SEARCH_DB", DEFAULT_SEARCH_DB_PATH)
).resolve()
PAGE_SIZE = 24
MAX_PAGE = 5_000
TAG_SPLIT_RE = re.compile(r"[,;|\n]+")

POPULAR_GENRES = (
    "pop",
    "rap",
    "rock",
    "electro",
    "piano",
    "trap",
    "hip hop",
    "violin",
    "metal",
    "dark",
    "house",
    "ambient",
    "female vocals",
    "hard rock",
    "edm",
    "jazz",
    "classical",
    "country",
    "reggae",
    "k-pop",
)

SORT_OPTIONS = {
    "play_desc": ("재생수 높은 순", "s.play_count_max DESC, s.upvote_count_max DESC, s.song_id ASC"),
    "play_asc": ("재생수 낮은 순", "s.play_count_max ASC, s.upvote_count_max DESC, s.song_id ASC"),
    "likes_desc": ("좋아요 높은 순", "s.upvote_count_max DESC, s.play_count_max DESC, s.song_id ASC"),
    "likes_asc": ("좋아요 낮은 순", "s.upvote_count_max ASC, s.play_count_max ASC, s.song_id ASC"),
    "newest": ("최근 생성 순", "s.created_at DESC, s.song_id ASC"),
}

GENRE_SORT_SQL = {
    "play_desc": "filter_tag.play_count_max DESC, filter_tag.upvote_count_max DESC, filter_tag.song_id ASC",
    "play_asc": "filter_tag.play_count_max ASC, filter_tag.upvote_count_max DESC, filter_tag.song_id ASC",
    "likes_desc": "filter_tag.upvote_count_max DESC, filter_tag.play_count_max DESC, filter_tag.song_id ASC",
    "likes_asc": "filter_tag.upvote_count_max ASC, filter_tag.play_count_max ASC, filter_tag.song_id ASC",
    "newest": "filter_tag.created_at DESC, filter_tag.song_id ASC",
}


@dataclass(frozen=True)
class SongPage:
    songs: list[dict[str, Any]]
    page: int
    page_size: int
    has_previous: bool
    has_next: bool
    elapsed_ms: float
    connect_ms: float
    query_ms: float
    format_ms: float
    strategy: str


def _connect() -> sqlite3.Connection:
    if not DB_PATH.is_file():
        raise RuntimeError(f"SQLite catalog not found: {DB_PATH}")
    uri = f"file:{DB_PATH.as_posix()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True, timeout=10.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    connection.execute("PRAGMA busy_timeout = 10000")
    connection.execute("PRAGMA temp_store = MEMORY")
    if SEARCH_DB_PATH.is_file():
        search_uri = f"file:{SEARCH_DB_PATH.as_posix()}?mode=ro&immutable=1"
        connection.execute("ATTACH DATABASE ? AS searchdb", (search_uri,))
    return connection


def _display_tags(raw_tags: str, limit: int = 6) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for part in TAG_SPLIT_RE.split(raw_tags or ""):
        tag = " ".join(part.strip().split())
        key = tag.casefold()
        if tag and key not in seen:
            result.append(tag)
            seen.add(key)
        if len(result) >= limit:
            break
    return result


def _format_number(value: int | None) -> str:
    return "—" if value is None else f"{value:,}"


def _format_range(minimum: int | None, maximum: int | None) -> str:
    if minimum is None and maximum is None:
        return "—"
    if minimum == maximum:
        return _format_number(minimum)
    return f"{_format_number(minimum)}–{_format_number(maximum)}"


def _song_dict(row: sqlite3.Row) -> dict[str, Any]:
    song_id = row["song_id"]
    hue = int(song_id.replace("-", "")[:6], 16) % 360
    creator = row["creator_name"] or row["creator_handle"] or "알 수 없는 창작자"
    return {
        "song_id": song_id,
        "title": row["title"],
        "creator_id": row["creator_id"],
        "creator_name": creator,
        "creator_handle": row["creator_handle"],
        "tags": _display_tags(row["tags"]),
        "raw_tags": row["tags"],
        "play_count_min": row["play_count_min"],
        "play_count_max": row["play_count_max"],
        "play_range": _format_range(row["play_count_min"], row["play_count_max"]),
        "upvote_count_min": row["upvote_count_min"],
        "upvote_count_max": row["upvote_count_max"],
        "upvote_range": _format_range(row["upvote_count_min"], row["upvote_count_max"]),
        "duration": row["duration"],
        "created_at": row["created_at"],
        "ko_candidate": bool(row["ko_candidate"]),
        "ko_candidate_reason": row["ko_candidate_reason"],
        "permission_status": row["permission_status"],
        "suno_url": f"https://suno.com/song/{song_id}",
        "art_hue": hue,
        "art_hue_secondary": (hue + 56) % 360,
        "initial": (row["title"].strip()[:1] or "♪").upper(),
    }


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _fts_query(value: str) -> str:
    tokens = re.findall(r"[^\W_]+", value, flags=re.UNICODE)
    return " AND ".join(f'"{token.replace(chr(34), chr(34) * 2)}"*' for token in tokens[:8])


def search_songs(
    *,
    query: str = "",
    genre: str = "",
    korean_only: bool = False,
    sort: str = "play_desc",
    page: int = 1,
    page_size: int = PAGE_SIZE,
) -> SongPage:
    import time

    started = time.perf_counter()
    query = " ".join(query.strip().split())[:100]
    genre = " ".join(genre.strip().casefold().split())[:100]
    sort = sort if sort in SORT_OPTIONS else "play_desc"
    page = max(1, min(page, MAX_PAGE))
    page_size = max(1, min(page_size, 48))

    conditions = ["s.state_conflict = 0"]
    where_params: list[Any] = []
    join_params: list[Any] = []
    joins: list[str] = []
    fts = _fts_query(query) if query else ""
    if query and SEARCH_DB_PATH.is_file() and fts:
        joins.append("JOIN searchdb.song_search ON song_search.song_id = s.song_id")
        conditions.append("song_search MATCH ?")
        where_params.append(fts)
    elif query:
        pattern = f"%{_escape_like(query)}%"
        conditions.append(
            """(
                s.title LIKE ? ESCAPE '\\' COLLATE NOCASE OR
                s.creator_name LIKE ? ESCAPE '\\' COLLATE NOCASE OR
                s.creator_handle LIKE ? ESCAPE '\\' COLLATE NOCASE OR
                s.tags LIKE ? ESCAPE '\\' COLLATE NOCASE
            )"""
        )
        where_params.extend([pattern, pattern, pattern, pattern])
    if genre:
        # A catalog can be used without its optional FTS/tag-sort index.
        # In that case use the catalog's normalized tag table and base sort.
        tag_table = "searchdb.tag_sort" if SEARCH_DB_PATH.is_file() else "song_tags"
        joins.append(
            f"JOIN {tag_table} filter_tag "
            "ON filter_tag.song_id = s.song_id AND filter_tag.tag = ?"
        )
        join_params.append(genre)
    if korean_only:
        conditions.append("s.ko_candidate = 1")

    where_sql = " AND ".join(conditions)
    from_sql = "FROM songs s " + " ".join(joins)
    order_sql = GENRE_SORT_SQL[sort] if genre and SEARCH_DB_PATH.is_file() else SORT_OPTIONS[sort][1]
    offset = (page - 1) * page_size
    sql = f"""
        SELECT
            s.song_id, s.title, s.creator_id, s.creator_name, s.creator_handle,
            s.tags, s.duration, s.created_at,
            s.play_count_min, s.play_count_max,
            s.upvote_count_min, s.upvote_count_max,
            s.ko_candidate, s.ko_candidate_reason, s.permission_status
        {from_sql}
        WHERE {where_sql}
        ORDER BY {order_sql}
        LIMIT ? OFFSET ?
    """
    params = [*join_params, *where_params, page_size + 1, offset]
    connect_started = time.perf_counter()
    connection = _connect()
    connect_ms = (time.perf_counter() - connect_started) * 1_000
    query_started = time.perf_counter()
    strategy = "joined_fts_sort" if query and fts else "catalog_query"
    try:
        # The default keyword sort previously joined every FTS match to the
        # 1.9 GiB catalog and then built a temporary B-tree.  For broad terms
        # such as "piano" that means tens of thousands of random PK reads just
        # to return 25 rows.  The existing popularity index already has the
        # exact requested order, so scan it in order and stop after the needed
        # matching IDs.  No data or index is changed.
        if (
            query
            and SEARCH_DB_PATH.is_file()
            and fts
            and not genre
            and sort == "play_desc"
        ):
            strategy = "fts_popularity_scan"
            matching_ids = {
                row[0]
                for row in connection.execute(
                    "SELECT song_id FROM searchdb.song_search WHERE song_search MATCH ?",
                    (fts,),
                )
            }
            # Rare queries are already cheap to join and may require scanning
            # most of the popularity index before finding a match.  Keep the
            # original plan for those and use the ordered scan only for broad
            # result sets where the temporary sort is the measured bottleneck.
            if len(matching_ids) <= 2_000:
                strategy = "joined_fts_sort_small"
                rows = connection.execute(sql, params).fetchall()
            else:
                selected_ids: list[str] = []
                target_size = offset + page_size + 1
                scan_conditions = ["state_conflict = 0"]
                if korean_only:
                    scan_conditions.append("ko_candidate = 1")
                scan_sql = f"""
                    SELECT song_id
                    FROM songs INDEXED BY idx_songs_popularity
                    WHERE {' AND '.join(scan_conditions)}
                    ORDER BY play_count_max DESC, upvote_count_max DESC, song_id ASC
                """
                for row in connection.execute(scan_sql):
                    if row[0] in matching_ids:
                        selected_ids.append(row[0])
                        if len(selected_ids) >= target_size:
                            break
                page_ids = selected_ids[offset:target_size]
                if page_ids:
                    placeholders = ",".join("?" for _ in page_ids)
                    fetched = connection.execute(
                        f"""
                        SELECT
                            song_id, title, creator_id, creator_name, creator_handle,
                            tags, duration, created_at,
                            play_count_min, play_count_max,
                            upvote_count_min, upvote_count_max,
                            ko_candidate, ko_candidate_reason, permission_status
                        FROM songs WHERE song_id IN ({placeholders})
                        """,
                        page_ids,
                    ).fetchall()
                    by_id = {row["song_id"]: row for row in fetched}
                    rows = [by_id[song_id] for song_id in page_ids if song_id in by_id]
                else:
                    rows = []
        else:
            rows = connection.execute(sql, params).fetchall()
    finally:
        connection.close()
    query_ms = (time.perf_counter() - query_started) * 1_000
    has_next = len(rows) > page_size
    format_started = time.perf_counter()
    songs = [_song_dict(row) for row in rows[:page_size]]
    format_ms = (time.perf_counter() - format_started) * 1_000
    elapsed_ms = (time.perf_counter() - started) * 1_000
    return SongPage(
        songs=songs,
        page=page,
        page_size=page_size,
        has_previous=page > 1,
        has_next=has_next,
        elapsed_ms=elapsed_ms,
        connect_ms=connect_ms,
        query_ms=query_ms,
        format_ms=format_ms,
        strategy=strategy,
    )


def songs_by_ids(song_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch a small ranked semantic-search page while preserving DB safety."""
    unique_ids = list(dict.fromkeys(song_ids))[:48]
    if not unique_ids:
        return {}
    placeholders = ",".join("?" for _ in unique_ids)
    sql = f"""
        SELECT
            song_id, title, creator_id, creator_name, creator_handle,
            tags, duration, created_at,
            play_count_min, play_count_max,
            upvote_count_min, upvote_count_max,
            ko_candidate, ko_candidate_reason, permission_status
        FROM songs
        WHERE state_conflict = 0 AND song_id IN ({placeholders})
    """
    with _connect() as connection:
        rows = connection.execute(sql, unique_ids).fetchall()
    return {row["song_id"]: _song_dict(row) for row in rows}


@lru_cache(maxsize=1)
def catalog_stats() -> dict[str, int | str]:
    with _connect() as connection:
        total = int(
            connection.execute(
                "SELECT value FROM catalog_meta WHERE key = 'catalog_candidate_count'"
            ).fetchone()[0]
        )
        conflicts = connection.execute(
            "SELECT COUNT(*) FROM songs WHERE state_conflict = 1"
        ).fetchone()[0]
        korean = connection.execute(
            "SELECT COUNT(*) FROM songs INDEXED BY idx_songs_ko_candidate WHERE ko_candidate = 1"
        ).fetchone()[0]
        readable = connection.execute("SELECT 1 FROM songs LIMIT 1").fetchone()[0] == 1
    return {
        "total": total,
        "discoverable": total - conflicts,
        "korean": korean,
        "conflicts": conflicts,
        "integrity": "readable" if readable else "unreadable",
    }


def explain_search(*, genre: str = "", korean_only: bool = False) -> list[str]:
    conditions = ["s.state_conflict = 0"]
    params: list[Any] = []
    from_sql = "FROM songs s"
    if genre:
        from_sql += (
            " JOIN searchdb.tag_sort filter_tag"
            " ON filter_tag.song_id = s.song_id AND filter_tag.tag = ?"
        )
        params.append(genre.casefold())
    if korean_only:
        conditions.append("s.ko_candidate = 1")
    sql = (
        "EXPLAIN QUERY PLAN SELECT s.song_id " + from_sql + " WHERE "
        + " AND ".join(conditions)
        + " ORDER BY filter_tag.play_count_max DESC, filter_tag.upvote_count_max DESC LIMIT 25"
    )
    with _connect() as connection:
        return [row[3] for row in connection.execute(sql, params)]
