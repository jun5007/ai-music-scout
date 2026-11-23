import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from scripts.step23_score_search_evaluation import method_metrics


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "step23_evaluation_queries.json"
EVAL_DIR = ROOT / "data" / "processed" / "step23_evaluation"
RESULTS = EVAL_DIR / "step23_ab_results.json"
RATINGS = EVAL_DIR / "step23_ratings.json"
METRICS = EVAL_DIR / "step23_metrics.json"
SAMPLE = ROOT / "data" / "processed" / "semantic_pilot" / "sample.jsonl"
EMBEDDINGS = ROOT / "data" / "processed" / "semantic_pilot" / "embeddings.npy"
WORKBOOK = ROOT / "outputs" / "step23_search_evaluation" / "step23_relevance_evaluation.xlsx"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_step23_has_30_unique_fixed_queries() -> None:
    config = _json(CONFIG)
    assert len(config["queries"]) == 30
    assert len({row["id"] for row in config["queries"]}) == 30
    assert all(row["query"].strip() and row["keyword_terms"] for row in config["queries"])
    assert len({row["type"] for row in config["queries"]}) >= 10


def test_step23_ab_results_use_same_fixed_5000_song_sample() -> None:
    results = _json(RESULTS)
    sample_ids = {
        json.loads(line)["song_id"]
        for line in SAMPLE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert len(sample_ids) == 5_000
    assert results["sample"]["count"] == 5_000
    assert results["sample"]["unique_song_ids"] == 5_000
    assert results["sample"]["catalog_linked_ids"] == 5_000
    assert results["sample"]["sha256"] == hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
    assert results["query_count"] == 30
    for query in results["queries"]:
        assert set(query["methods"]) == {"A", "B"}
        assert len(query["methods"]["A"]) == len(query["methods"]["B"]) == 5
        for ranking in query["methods"].values():
            assert [row["rank"] for row in ranking] == [1, 2, 3, 4, 5]
            assert {row["song_id"] for row in ranking} <= sample_ids


def test_step23_embedding_order_contract_and_shape_are_unchanged() -> None:
    results = _json(RESULTS)
    matrix = np.load(EMBEDDINGS, mmap_mode="r", allow_pickle=False)
    assert matrix.shape == (5_000, 384)
    assert matrix.dtype == np.float32
    assert results["embeddings"]["row_order_source"] == "sample.jsonl line order"
    assert results["embeddings"]["sha256"] == hashlib.sha256(EMBEDDINGS.read_bytes()).hexdigest()
    assert results["conditions"]["C"] == "not_run"


def test_metrics_are_withheld_until_complete_numeric_human_ratings() -> None:
    metrics = _json(METRICS)
    ratings = _json(RATINGS)
    assert ratings["judgments"] == {}
    assert metrics["metrics_available"] is False
    assert metrics["completed_query_counts"] == {"A": 0, "B": 0, "C": 0}
    ranking = [{"song_id": value} for value in "abcde"]
    complete = method_metrics(ranking, dict(zip("abcde", [3, 2, 1, 0, 3])))
    assert complete["complete"] is True
    assert complete["precision_at_5"] == 0.6
    incomplete = method_metrics(ranking, {"a": 3, "b": 2, "c": "unjudgeable", "d": 0, "e": 3})
    assert incomplete["complete"] is False


def test_step23_workbook_is_blind_and_starts_unrated() -> None:
    assert WORKBOOK.is_file()
    with zipfile.ZipFile(WORKBOOK) as archive:
        assert archive.testzip() is None
        xml_text = "\n".join(
            archive.read(name).decode("utf-8", errors="ignore")
            for name in archive.namelist()
            if name.endswith(".xml")
        )
    assert "관련도 점수" in xml_text
    assert "판단 불가" in xml_text
    assert "keyword_score" not in xml_text
    assert "similarity" not in xml_text
    assert "원래 순위" in xml_text  # 안내문에서 숨긴다고 설명한다.


def test_step23_private_results_and_workbook_are_git_ignored() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/processed/step23_evaluation/" in gitignore
    assert "outputs/step23_search_evaluation/" in gitignore

