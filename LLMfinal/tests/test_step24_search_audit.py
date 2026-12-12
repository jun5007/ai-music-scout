import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STEP23_DIR = ROOT / "data" / "processed" / "step23_evaluation"
STEP24_DIR = ROOT / "data" / "processed" / "step24_evaluation"
SAMPLE = ROOT / "data" / "processed" / "semantic_pilot" / "sample.jsonl"
AUDIT = STEP24_DIR / "step24_fairness_audit.json"
PILOT = STEP24_DIR / "step24_pilot_plan.json"
WORKBOOK = ROOT / "outputs" / "step24_search_audit" / "step24_pilot_relevance_evaluation.xlsx"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_step24_confirms_same_5000_population_and_document_fields() -> None:
    audit = _json(AUDIT)
    sample_ids = {
        json.loads(line)["song_id"]
        for line in SAMPLE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert len(sample_ids) == 5_000
    assert audit["same_population"] is True
    assert audit["same_document_fields"] == ["title", "tags"]
    assert audit["sample"]["count"] == audit["sample"]["unique_ids"] == 5_000
    assert audit["sample"]["sha256"] == hashlib.sha256(SAMPLE.read_bytes()).hexdigest()


def test_step24_reproduces_overlap_without_inventing_quality_labels() -> None:
    audit = _json(AUDIT)
    assert audit["aggregate"]["overlap_total"] == 2
    assert audit["aggregate"]["overlap_slots"] == 150
    assert audit["aggregate"]["overlap_ratio"] == 0.0133
    assert audit["aggregate"]["A_rows_with_fixed_literal_evidence"] == 150
    assert audit["aggregate"]["A_nonboundary_term_matches"] == 45
    assert "human_rating" not in json.dumps(audit, ensure_ascii=False)


def test_step24_records_query_language_and_timing_asymmetry() -> None:
    audit = _json(AUDIT)
    assert audit["language_coverage"]["english_only_query_count"] == 0
    assert audit["language_coverage"]["all_queries_contain_korean"] is True
    assert audit["timing_scope"]["B_initialization_separate_ms"] > 0
    assert "substring" in audit["query_processing"]["A"]
    assert "query prefix" in audit["query_processing"]["B"]


def test_step24_pilot_is_a_blind_subset_of_step23_results() -> None:
    source = _json(STEP23_DIR / "step23_ab_results.json")
    pilot = _json(PILOT)
    source_by_id = {row["id"]: row for row in source["queries"]}
    assert pilot["query_count"] == 10
    assert pilot["candidate_count"] == 98
    assert pilot["human_judgments_present"] is False
    assert len({row["id"] for row in pilot["queries"]}) == 10
    for row in pilot["queries"]:
        source_ids = {item["song_id"] for item in source_by_id[row["id"]]["candidates_blind"]}
        pilot_ids = {item["song_id"] for item in row["candidates_blind"]}
        assert pilot_ids == source_ids
        assert row["selection_reason"]
        assert all(set(item) == {"song_id", "title", "tags"} for item in row["candidates_blind"])


def test_step24_workbook_is_valid_blind_and_unrated() -> None:
    assert WORKBOOK.is_file()
    with zipfile.ZipFile(WORKBOOK) as archive:
        assert archive.testzip() is None
        xml_text = "\n".join(
            archive.read(name).decode("utf-8", errors="ignore")
            for name in archive.namelist()
            if name.endswith(".xml")
        )
    assert "STEP 24 소규모 검색 관련도 평가" in xml_text
    assert "관련도 점수" in xml_text
    assert "판단 불가" in xml_text
    assert "keyword_score" not in xml_text
    assert "similarity" not in xml_text
    assert "popularity" not in xml_text


def test_step24_private_outputs_are_git_ignored() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/processed/step24_evaluation/" in gitignore
    assert "outputs/step24_search_audit/" in gitignore
