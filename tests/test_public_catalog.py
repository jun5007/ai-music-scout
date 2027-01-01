"""Data-free tests of the public synthetic catalog; no model or network calls."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import database
from scripts.create_demo_fixture import build_demo


class PublicCatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.catalog, self.search = build_demo(Path(self.tmp.name))
        paths = patch.multiple(database, DB_PATH=self.catalog, SEARCH_DB_PATH=self.search)
        paths.start()
        self.addCleanup(paths.stop)
        database.catalog_stats.cache_clear()
        self.addCleanup(database.catalog_stats.cache_clear)

    def test_fixture_has_no_audio_or_source_prompt(self):
        with sqlite3.connect(self.catalog) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM songs").fetchone()[0], 60)
            self.assertEqual(conn.execute(
                "SELECT count(*) FROM songs WHERE audio_url <> '' OR source_prompt <> ''"
            ).fetchone()[0], 0)
            self.assertEqual(conn.execute("SELECT count(DISTINCT permission_status) FROM songs").fetchone()[0], 1)
        self.assertEqual(database.catalog_stats()["korean"], 12)

    def test_fixture_does_not_overwrite_without_force(self):
        with self.assertRaises(FileExistsError):
            build_demo(Path(self.tmp.name))

    def test_genre_search_with_and_without_index(self):
        indexed = database.search_songs(genre="PIANO", sort="play_asc")
        with patch.object(database, "SEARCH_DB_PATH", self.search.with_name("missing.sqlite")):
            fallback = database.search_songs(genre="PIANO", sort="play_asc")
        self.assertEqual(len(indexed.songs), 10)
        self.assertEqual([s["song_id"] for s in indexed.songs], [s["song_id"] for s in fallback.songs])

    def test_keyword_and_genre_filter_intersection_without_index(self):
        with patch.object(database, "SEARCH_DB_PATH", self.search.with_name("missing.sqlite")):
            results = database.search_songs(query="calm", genre="piano")
        self.assertEqual(len(results.songs), 10)
        self.assertTrue(all("piano" in s["tags"] and "calm" in s["tags"] for s in results.songs))

    def test_pagination_no_duplicate_across_full_catalog(self):
        pages = [database.search_songs(page=i, page_size=24) for i in (1, 2, 3)]
        ids = [s["song_id"] for p in pages for s in p.songs]
        self.assertEqual(len(ids), 60)
        self.assertEqual(len(set(ids)), 60)
        self.assertEqual([p.has_next for p in pages], [True, True, False])

    def test_korean_filter_and_lookup(self):
        results = database.search_songs(korean_only=True)
        self.assertEqual(len(results.songs), 12)
        self.assertTrue(all(s["ko_candidate"] for s in results.songs))
        first = results.songs[0]["song_id"]
        self.assertEqual(set(database.songs_by_ids([first, first, "unknown"])), {first})

    def test_search_metacharacters_do_not_expand_or_break(self):
        with patch.object(database, "SEARCH_DB_PATH", self.search.with_name("missing.sqlite")):
            self.assertEqual(database.search_songs(query="%").songs, [])
            self.assertEqual(database.search_songs(query="' OR 1=1 --").songs, [])
        self.assertEqual(database.search_songs(query="unmatchedxyz").songs, [])

    def test_conflicts_excluded_from_search_and_id_lookup(self):
        item = database.search_songs().songs[0]["song_id"]
        with sqlite3.connect(self.catalog) as conn:
            conn.execute("UPDATE songs SET state_conflict=1 WHERE song_id=?", (item,))
        self.assertNotIn(item, [s["song_id"] for s in database.search_songs().songs])
        self.assertEqual(database.songs_by_ids([item]), {})


if __name__ == "__main__":
    unittest.main()
