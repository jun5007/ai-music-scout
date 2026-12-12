import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "processed" / "lyrics_review" / "step22_selection_manifest.json"
WORKBOOK = ROOT / "data" / "processed" / "lyrics_review" / "step22_manual_review_30.xlsx"
SAMPLE = ROOT / "data" / "processed" / "semantic_pilot" / "sample.jsonl"


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_step22_manifest_is_unreviewed_stratified_30_song_pilot() -> None:
    manifest = _manifest()
    assert manifest["status"] == "prepared_unreviewed"
    assert manifest["selected_count"] == 30
    assert manifest["stratum_counts"] == {
        "lyrics_candidate": 10,
        "instrumental_candidate": 6,
        "mixed_or_conflicting": 8,
        "unknown": 6,
    }
    assert manifest["human_labels_filled"] is False
    assert manifest["source_prompt_included"] is False


def test_step22_records_are_unique_diverse_and_do_not_contain_prompt_text() -> None:
    manifest = _manifest()
    records = manifest["records"]
    song_ids = [record["song_id"] for record in records]
    creator_ids = [record["creator_id"] for record in records]
    assert len(song_ids) == len(set(song_ids)) == 30
    assert len(creator_ids) == len(set(creator_ids)) == manifest["unique_creators"] == 30
    assert sum(bool(record["ko_candidate"]) for record in records) == manifest["ko_candidate_count"] == 11
    for record in records:
        assert "source_prompt" not in record
        assert len(record["source_prompt_sha256"]) == 64
        int(record["source_prompt_sha256"], 16)


def test_step22_selection_is_subset_of_exact_step9_sample() -> None:
    manifest = _manifest()
    sample_ids = {
        json.loads(line)["song_id"]
        for line in SAMPLE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    selected_ids = {record["song_id"] for record in manifest["records"]}
    assert len(sample_ids) == 5000
    assert selected_ids <= sample_ids
    assert hashlib.sha256(SAMPLE.read_bytes()).hexdigest() == manifest["sample_sha256"]


def test_step22_workbook_is_valid_and_contains_no_prompt_field() -> None:
    assert WORKBOOK.is_file()
    with zipfile.ZipFile(WORKBOOK) as archive:
        assert archive.testzip() is None
        xml_text = "\n".join(
            archive.read(name).decode("utf-8", errors="ignore")
            for name in archive.namelist()
            if name.endswith(".xml")
        )
    assert "source_prompt SHA-256" in xml_text
    assert "source_prompt 원문" not in xml_text
    assert "실제 가사 본문" in xml_text
    assert "권한 확인 상태" in xml_text


def test_step22_private_outputs_are_git_ignored() -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/processed/lyrics_review/" in gitignore

