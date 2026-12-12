"""Create a deterministic, synthetic catalog for the public portfolio demo."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "demo"

GENRES = (
    ("piano", "ambient", "calm"),
    ("rock", "guitar", "energetic"),
    ("jazz", "saxophone", "smooth"),
    ("k-pop", "female vocals", "bright"),
    ("hip hop", "rap", "rhythmic"),
    ("classical", "strings", "instrumental"),
)


def build_demo(output_dir: Path, *, force: bool = False) -> tuple[Path, Path]:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = output_dir / "suno_catalog.sqlite"
    search = output_dir / "suno_search.sqlite"
    if not force and (catalog.exists() or search.exists()):
        raise FileExistsError("demo databases already exist; use --force to replace them")
    for path in (catalog, search):
        if path.exists():
            path.unlink()

    rows = []
    for index in range(60):
        tags = GENRES[index % len(GENRES)]
        song_id = str(uuid5(NAMESPACE_URL, f"ai-music-scout-demo-{index:03d}"))
        rows.append(
            (
                song_id,
                f"Synthetic Track {index + 1:02d}",
                f"creator-{index % 12:02d}",
                f"Demo Artist {index % 12 + 1:02d}",
                f"demo_artist_{index % 12 + 1:02d}",
                ", ".join(tags),
                "Synthetic metadata generated for the public demo.",
                "",
                120.0 + index,
                f"2026-01-{index % 28 + 1:02d}T00:00:00Z",
                1000 + index * 37,
                1000 + index * 37,
                10 + index,
                10 + index,
                "",
                1 if index % 5 == 0 else 0,
                "synthetic demo flag" if index % 5 == 0 else "",
                "synthetic_demo_v1",
                0,
                0,
                0,
                0,
                "synthetic_demo",
                1,
                0,
                "complete",
                1,
            )
        )

    with sqlite3.connect(catalog) as connection:
        connection.executescript(
            """
            CREATE TABLE songs (
                song_id TEXT PRIMARY KEY, title TEXT NOT NULL, creator_id TEXT,
                creator_name TEXT, creator_handle TEXT, tags TEXT NOT NULL,
                description TEXT, source_prompt TEXT NOT NULL, duration REAL,
                created_at TEXT, play_count_min INTEGER, play_count_max INTEGER,
                upvote_count_min INTEGER, upvote_count_max INTEGER,
                audio_url TEXT NOT NULL, ko_candidate INTEGER NOT NULL,
                ko_candidate_reason TEXT, metadata_selection_policy TEXT NOT NULL,
                state_conflict INTEGER NOT NULL, public_conflict INTEGER NOT NULL,
                trashed_conflict INTEGER NOT NULL, status_conflict INTEGER NOT NULL,
                permission_status TEXT NOT NULL, is_public_selected INTEGER,
                is_trashed_selected INTEGER, status_selected TEXT,
                source_record_count INTEGER NOT NULL
            ) WITHOUT ROWID;
            CREATE INDEX idx_songs_ko_candidate ON songs(ko_candidate, song_id);
            CREATE INDEX idx_songs_state_conflict ON songs(state_conflict, song_id);
            CREATE INDEX idx_songs_created_at ON songs(created_at);
            CREATE INDEX idx_songs_popularity ON songs(play_count_max DESC, upvote_count_max DESC);
            CREATE INDEX idx_songs_title ON songs(title);
            CREATE TABLE song_tags (
                song_id TEXT NOT NULL, tag TEXT NOT NULL,
                PRIMARY KEY (song_id, tag)
            ) WITHOUT ROWID;
            CREATE TABLE catalog_meta (
                key TEXT PRIMARY KEY, value TEXT NOT NULL
            ) WITHOUT ROWID;
            """
        )
        connection.executemany(
            "INSERT INTO songs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        tag_rows = [
            (row[0], tag)
            for row in rows
            for tag in (item.strip().casefold() for item in row[5].split(","))
        ]
        connection.executemany("INSERT INTO song_tags VALUES (?,?)", tag_rows)
        connection.execute(
            "INSERT INTO catalog_meta VALUES ('catalog_candidate_count', ?)",
            (str(len(rows)),),
        )

    with sqlite3.connect(search) as connection:
        connection.executescript(
            """
            CREATE VIRTUAL TABLE song_search USING fts5(
                song_id UNINDEXED, title, creator_name, creator_handle, tags,
                tokenize = 'unicode61 remove_diacritics 2'
            );
            CREATE TABLE tag_sort (
                tag TEXT NOT NULL, song_id TEXT NOT NULL, ko_candidate INTEGER NOT NULL,
                play_count_max INTEGER NOT NULL, upvote_count_max INTEGER NOT NULL,
                created_at TEXT NOT NULL, PRIMARY KEY (tag, song_id)
            ) WITHOUT ROWID;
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
        connection.executemany(
            "INSERT INTO song_search VALUES (?,?,?,?,?)",
            [(row[0], row[1], row[3], row[4], row[5]) for row in rows],
        )
        connection.executemany(
            "INSERT INTO tag_sort VALUES (?,?,?,?,?,?)",
            [
                (tag, row[0], row[15], row[11], row[13], row[9])
                for row in rows
                for tag in (item.strip().casefold() for item in row[5].split(","))
            ],
        )
    return catalog, search


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    catalog, search = build_demo(args.output_dir, force=args.force)
    print(f"created synthetic catalog: {catalog}")
    print(f"created synthetic search index: {search}")


if __name__ == "__main__":
    main()

