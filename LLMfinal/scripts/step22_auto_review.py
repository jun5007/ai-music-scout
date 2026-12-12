"""Automatically review the 30 STEP 22 prompts without persisting prompt text.

This is a deterministic heuristic triage, not human verification and not a
rights determination. The catalog is opened read-only and the manual workbook
is hashed but never edited.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

from step21_lyrics_audit import INSTRUCTION_RE, SECTION_RE, WORD_RE, prompt_features


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "processed" / "suno_catalog.sqlite"
SELECTION = ROOT / "data" / "processed" / "lyrics_review" / "step22_selection_manifest.json"
MANUAL_WORKBOOK = ROOT / "data" / "processed" / "lyrics_review" / "step22_manual_review_30.xlsx"
OUTPUT = ROOT / "data" / "processed" / "lyrics_review" / "step22_auto_review_results.json"

DIRECTIVE_LINE_RE = re.compile(
    r"(?:^|\b)(?:style|genre|bpm|tempo|key|vocal|voice|instrumentation|mood|"
    r"make|create|generate|song about|male singer|female singer|"
    r"male vocal|female vocal)(?:\b|\s*:)|스타일|장르|템포|조성|악기|분위기|"
    r"남성\s*보컬|여성\s*보컬|만들어|생성",
    re.IGNORECASE,
)
BRACKET_LINE_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def readonly_connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def structural_metrics(prompt: str) -> dict:
    normalized = prompt.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = [line.strip() for line in normalized.split("\n") if line.strip()]
    section_indexes = [index for index, line in enumerate(lines) if SECTION_RE.match(line)]
    first_section = section_indexes[0] if section_indexes else None
    candidate_lines = lines[first_section + 1 :] if first_section is not None else lines
    prose_lines = [
        line
        for line in candidate_lines
        if not BRACKET_LINE_RE.match(line) and not DIRECTIVE_LINE_RE.search(line)
    ]
    prose_tokens = [WORD_RE.findall(line) for line in prose_lines]
    token_count = sum(len(tokens) for tokens in prose_tokens)
    natural_lines = sum(len(tokens) >= 4 for tokens in prose_tokens)
    directive_lines = sum(bool(DIRECTIVE_LINE_RE.search(line)) for line in lines)
    bracket_directives = sum(bool(BRACKET_LINE_RE.match(line) and not SECTION_RE.match(line)) for line in lines)
    comma_dense_lines = sum(line.count(",") >= 3 and len(WORD_RE.findall(line)) <= 30 for line in lines)
    natural_body = natural_lines >= 3 and token_count >= 20
    return {
        "natural_body_lines": natural_lines,
        "natural_body_tokens": token_count,
        "directive_lines": directive_lines,
        "bracket_directives": bracket_directives,
        "comma_dense_lines": comma_dense_lines,
        "natural_body": natural_body,
    }


def judgment(value: str, confidence: str, reason: str) -> dict:
    return {"value": value, "confidence": confidence, "reason": reason}


def auto_review(prompt: str) -> dict:
    base = prompt_features(prompt)
    extra = structural_metrics(prompt)
    marker_body = base["category"] == "marker_with_body"
    unmarked_body = base["category"] == "unmarked_multiline_candidate" and extra["natural_body"]
    explicit_instrumental = base["explicit_instrumental"]
    instruction_signal = base["instruction_hits"] + extra["directive_lines"] + extra["bracket_directives"]

    if marker_body and base["body_line_count"] >= 4 and base["body_token_count"] >= 30:
        lyrics = judgment("예", "높음", f"섹션 표식 뒤 본문 {base['body_line_count']}줄·{base['body_token_count']}토큰 검출")
    elif marker_body:
        lyrics = judgment("예", "보통", f"섹션 표식 뒤 최소 본문 기준 충족({base['body_line_count']}줄·{base['body_token_count']}토큰)")
    elif unmarked_body:
        lyrics = judgment("예", "보통", f"표식은 없지만 자연어형 다중행 {extra['natural_body_lines']}줄·{extra['natural_body_tokens']}토큰 검출")
    elif explicit_instrumental and not extra["natural_body"]:
        lyrics = judgment("아니오", "높음", "기악·보컬 없음 신호가 있고 충분한 자연어 본문은 미검출")
    elif base["category"] == "instruction_or_tag_like":
        lyrics = judgment("아니오", "보통", "짧은 태그·지시문 구조이며 충분한 자연어 본문은 미검출")
    else:
        lyrics = judgment("불확실", "낮음", "섹션 표식·충분한 자연어 본문·명시적 비가사 신호가 부족")

    if lyrics["value"] == "예" and instruction_signal >= 2:
        mixed = judgment("예", "높음", f"본문 후보와 생성 지시 신호 {instruction_signal}개가 함께 검출")
    elif lyrics["value"] == "예" and instruction_signal == 1:
        mixed = judgment("예", "보통", "본문 후보와 생성 지시 신호 1개가 함께 검출")
    elif lyrics["value"] == "예":
        mixed = judgment("아니오", "보통", "본문 후보는 있으나 정의된 생성 지시 신호는 미검출")
    elif instruction_signal > 0:
        mixed = judgment("아니오", "보통", "지시 신호는 있으나 함께 섞인 가사 본문 후보가 확인되지 않음")
    else:
        mixed = judgment("불확실" if lyrics["value"] == "불확실" else "아니오", "낮음" if lyrics["value"] == "불확실" else "보통", "본문과 지시문 혼합을 확정할 구조 근거가 부족")

    if explicit_instrumental and lyrics["value"] == "아니오":
        instrumental = judgment("예", "높음", "기악·보컬 없음 표현이 있고 가사 본문 후보는 미검출")
    elif explicit_instrumental and lyrics["value"] == "예":
        instrumental = judgment("불확실", "낮음", "기악 신호와 가사 본문 후보가 동시에 검출되어 충돌")
    elif lyrics["value"] == "예":
        instrumental = judgment("아니오", "보통", "가사 본문 후보가 있고 명시적 기악 신호는 미검출")
    else:
        instrumental = judgment("불확실", "낮음", "가사·기악 어느 쪽도 확정할 구조 근거가 부족")

    conflicts: list[str] = []
    if base["instrumental_lyric_conflict"] or (explicit_instrumental and lyrics["value"] == "예"):
        conflicts.append("가사 본문과 기악 신호 충돌")
    if lyrics["value"] == "불확실":
        conflicts.append("가사 본문 판정 불확실")
    if instrumental["value"] == "불확실":
        conflicts.append("기악 판정 불확실")
    if mixed["value"] == "불확실":
        conflicts.append("지시문 혼합 판정 불확실")
    if any(item["confidence"] == "낮음" for item in (lyrics, mixed, instrumental)):
        conflicts.append("낮은 신뢰 판정 포함")
    conflicts = list(dict.fromkeys(conflicts))
    review_required = bool(conflicts)
    unjudgeable = judgment(
        "예" if review_required else "아니오",
        "높음" if review_required and base["instrumental_lyric_conflict"] else "보통",
        "; ".join(conflicts) if conflicts else "정의된 구조 규칙 사이의 직접 충돌 없음",
    )
    overall_confidence = "낮음" if review_required else (
        "높음" if all(item["confidence"] == "높음" for item in (lyrics, mixed, instrumental)) else "보통"
    )
    return {
        "lyrics_body_candidate": lyrics,
        "generation_instruction_mixed": mixed,
        "instrumental_candidate": instrumental,
        "unjudgeable": unjudgeable,
        "review_status": "검토 필요" if review_required else "자동 판정 가능",
        "overall_confidence": overall_confidence,
        "conflict_reasons": conflicts,
        "structural_evidence": {
            "base_category": base["category"],
            "marker_names": base["marker_names"],
            "char_count": base["char_count"],
            "line_count": base["line_count"],
            "body_line_count": base["body_line_count"],
            "body_token_count": base["body_token_count"],
            "natural_body_lines": extra["natural_body_lines"],
            "natural_body_tokens": extra["natural_body_tokens"],
            "instruction_signal_count": instruction_signal,
            "explicit_instrumental": explicit_instrumental,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--manual-workbook", type=Path, default=MANUAL_WORKBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    records = selection["records"]
    if len(records) != 30 or len({record["song_id"] for record in records}) != 30:
        raise RuntimeError("STEP 22 selection must contain 30 unique songs")

    manual_hash_before = sha256_file(args.manual_workbook)
    catalog_stat_before = args.catalog.stat()
    ids = [record["song_id"] for record in records]
    placeholders = ",".join("?" for _ in ids)
    started = time.perf_counter()
    with readonly_connection(args.catalog) as connection:
        rows = connection.execute(
            f"SELECT song_id, source_prompt FROM songs WHERE song_id IN ({placeholders})",
            ids,
        ).fetchall()
    prompt_by_id = {song_id: prompt or "" for song_id, prompt in rows}
    if set(prompt_by_id) != set(ids):
        raise RuntimeError("One or more selected songs are missing from the catalog")

    results: list[dict] = []
    for record in records:
        prompt = prompt_by_id[record["song_id"]]
        if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != record["source_prompt_sha256"]:
            raise RuntimeError(f"source_prompt hash mismatch: {record['song_id']}")
        review = auto_review(prompt)
        results.append({
            "review_order": record["review_order"],
            "song_id": record["song_id"],
            "title": record["title"],
            "creator_name": record["creator_name"],
            "tags": record["tags"],
            "selection_stratum": record["selection_stratum"],
            "selection_subgroup": record["selection_subgroup"],
            "source_prompt_sha256": record["source_prompt_sha256"],
            **review,
            "permission_status": "미확인",
            "human_verified": False,
        })

    confidence_counts = Counter(result["overall_confidence"] for result in results)
    review_counts = Counter(result["review_status"] for result in results)
    rights_counts = Counter(result["permission_status"] for result in results)
    decision_counts = {
        field: dict(Counter(result[field]["value"] for result in results))
        for field in ("lyrics_body_candidate", "generation_instruction_mixed", "instrumental_candidate", "unjudgeable")
    }
    output = {
        "schema_version": 1,
        "status": "automatic_heuristic_review_not_human_verified",
        "classifier": "STEP21_rules_plus_structural_line_analysis",
        "selected_count": 30,
        "source_prompt_included": False,
        "human_labels_modified": False,
        "rights_default": "미확인",
        "manual_workbook_sha256_before": manual_hash_before,
        "catalog_size_before": catalog_stat_before.st_size,
        "catalog_mtime_ns_before": catalog_stat_before.st_mtime_ns,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "summary": {
            "confidence_counts": dict(confidence_counts),
            "review_status_counts": dict(review_counts),
            "rights_counts": dict(rights_counts),
            "decision_counts": decision_counts,
        },
        "records": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if sha256_file(args.manual_workbook) != manual_hash_before:
        raise RuntimeError("Manual workbook changed during automatic review")
    catalog_stat_after = args.catalog.stat()
    if (catalog_stat_after.st_size, catalog_stat_after.st_mtime_ns) != (catalog_stat_before.st_size, catalog_stat_before.st_mtime_ns):
        raise RuntimeError("Catalog metadata changed during read-only review")

    print(json.dumps({
        "status": output["status"],
        "selected_count": 30,
        "confidence_counts": output["summary"]["confidence_counts"],
        "review_status_counts": output["summary"]["review_status_counts"],
        "rights_counts": output["summary"]["rights_counts"],
        "source_prompt_included": False,
        "manual_workbook_unchanged": True,
        "elapsed_seconds": output["elapsed_seconds"],
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()

