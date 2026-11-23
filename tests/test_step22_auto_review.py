import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "processed" / "lyrics_review" / "step22_auto_review_results.json"
MANUAL = ROOT / "data" / "processed" / "lyrics_review" / "step22_manual_review_30.xlsx"
WORKBOOK = ROOT / "outputs" / "step22_auto_review" / "step22_auto_review_30.xlsx"


def _results() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def test_auto_review_has_30_nonhuman_records_without_prompt_text() -> None:
    data = _results()
    assert data["status"] == "automatic_heuristic_review_not_human_verified"
    assert data["selected_count"] == 30
    assert data["source_prompt_included"] is False
    assert data["human_labels_modified"] is False
    assert len(data["records"]) == 30
    assert len({record["song_id"] for record in data["records"]}) == 30
    for record in data["records"]:
        assert "source_prompt" not in record
        assert record["human_verified"] is False
        assert record["permission_status"] == "미확인"


def test_auto_review_summary_matches_record_values() -> None:
    data = _results()
    records = data["records"]
    assert sum(record["review_status"] == "검토 필요" for record in records) == 13
    assert sum(record["review_status"] == "자동 판정 가능" for record in records) == 17
    assert sum(record["overall_confidence"] == "낮음" for record in records) == 13
    assert sum(record["overall_confidence"] == "보통" for record in records) == 17
    assert data["summary"]["rights_counts"] == {"미확인": 30}


def test_each_auto_judgment_has_value_confidence_and_reason() -> None:
    data = _results()
    for record in data["records"]:
        for field in (
            "lyrics_body_candidate",
            "generation_instruction_mixed",
            "instrumental_candidate",
            "unjudgeable",
        ):
            judgment = record[field]
            assert judgment["value"] in {"예", "아니오", "불확실"}
            assert judgment["confidence"] in {"높음", "보통", "낮음"}
            assert judgment["reason"].strip()


def test_manual_workbook_hash_is_preserved_in_auto_results() -> None:
    import hashlib

    digest = hashlib.sha256(MANUAL.read_bytes()).hexdigest()
    assert digest == _results()["manual_workbook_sha256_before"]


def test_auto_workbook_is_valid_separate_file_without_prompt_text() -> None:
    assert WORKBOOK.is_file()
    assert WORKBOOK.resolve() != MANUAL.resolve()
    with zipfile.ZipFile(WORKBOOK) as archive:
        assert archive.testzip() is None
        xml_text = "\n".join(
            archive.read(name).decode("utf-8", errors="ignore")
            for name in archive.namelist()
            if name.endswith(".xml")
        )
    assert "자동 규칙 기반 분류" in xml_text
    assert "사람 검증" in xml_text
    assert "source_prompt SHA-256" in xml_text
    assert "source_prompt 원문" not in xml_text


def test_auto_review_outputs_are_git_ignored() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/processed/lyrics_review/" in gitignore
    assert "outputs/step22_auto_review/" in gitignore

