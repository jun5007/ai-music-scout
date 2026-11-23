import json
from pathlib import Path

import numpy as np

from scripts.step09_semantic_search_pilot import (
    Song,
    band_for,
    genre_bucket,
    keyword_tokens,
    stable_score,
)


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "processed" / "semantic_pilot"


def test_document_uses_only_title_and_tags():
    song = Song(
        song_id="id", title="Night Drive", creator_id="creator",
        creator_name="Name", creator_handle="handle", tags="synthwave, retro",
        play_count_min=1, play_count_max=2, upvote_count_min=0,
        upvote_count_max=1, ko_candidate=0, popularity_band="Q1",
        genre_bucket="synthwave",
    )
    assert song.document == "passage: Title: Night Drive. Tags: synthwave, retro."
    assert "audio" not in song.__dict__
    assert "prompt" not in song.__dict__
    assert "description" not in song.__dict__


def test_sampling_helpers_are_deterministic():
    assert stable_score("same-id", 20261116) == stable_score("same-id", 20261116)
    assert stable_score("same-id", 20261116) != stable_score("same-id", 20261117)
    assert band_for(2, [2, 4, 7]) == "Q1"
    assert band_for(3, [2, 4, 7]) == "Q2"
    assert band_for(8, [2, 4, 7]) == "Q4"
    assert genre_bucket("dreamy synthwave, retro") == "synthwave"


def test_keyword_baseline_keeps_meaningful_korean_tokens():
    tokens = keyword_tokens("비 오는 날 듣기 좋은 잔잔한 피아노 음악")
    assert "피아노" in tokens
    assert "음악" not in tokens


def test_existing_pilot_artifacts_when_present():
    sample_path = PILOT / "sample.jsonl"
    embedding_path = PILOT / "embeddings.npy"
    metadata_path = PILOT / "run_metadata.json"
    if not (sample_path.exists() and embedding_path.exists() and metadata_path.exists()):
        return

    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
    matrix = np.load(embedding_path, mmap_mode="r")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert len(rows) == 5_000
    assert len({row["song_id"] for row in rows}) == 5_000
    assert matrix.shape == (5_000, 384)
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=2e-6)
    assert metadata["safety"] == {
        "source_prompt_used": False,
        "description_used": False,
        "audio_url_used": False,
        "audio_accessed": False,
        "external_ai_api_used": False,
    }
    assert set(rows[0]) == {
        "song_id", "title", "creator_id", "creator_name", "creator_handle",
        "tags", "play_count_min", "play_count_max", "upvote_count_min",
        "upvote_count_max", "ko_candidate", "popularity_band", "genre_bucket",
    }
