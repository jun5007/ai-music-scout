"""Audit STEP 23 A/B fairness and prepare a 10-query blind pilot.

This script reads existing STEP 23 artifacts only. It does not run E5, Qwen3,
or modify the catalog, embeddings, website, or the 30-query workbook.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "step23_evaluation_queries.json"
RESULTS = ROOT / "data" / "processed" / "step23_evaluation" / "step23_ab_results.json"
SAMPLE = ROOT / "data" / "processed" / "semantic_pilot" / "sample.jsonl"
OUTPUT_DIR = ROOT / "data" / "processed" / "step24_evaluation"
PILOT_QUERY_IDS = [
    "q01_rain_piano",
    "q04_dreamy_night",
    "q05_focus_instrumental",
    "q06_hiphop_rap",
    "q08_cinematic_orchestra",
    "q15_korean_fusion",
    "q20_cyberpunk_electronic",
    "q21_latin_salsa",
    "q27_cute_kpop",
    "q28_sleep_lofi",
]
TOKEN_CHAR_CLASS = r"0-9A-Za-z가-힣"
HANGUL_RE = re.compile(r"[가-힣]")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def boundary_match(term: str, text: str) -> bool:
    pattern = rf"(?<![{TOKEN_CHAR_CLASS}]){re.escape(term.casefold())}(?![{TOKEN_CHAR_CLASS}])"
    return re.search(pattern, text.casefold()) is not None


def matched_terms(terms: list[str], text: str) -> list[str]:
    folded = text.casefold()
    return [term for term in terms if term.casefold() in folded]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    results = json.loads(args.results.read_text(encoding="utf-8"))
    sample = [json.loads(line) for line in args.sample.read_text(encoding="utf-8").splitlines() if line.strip()]
    sample_by_id = {row["song_id"]: row for row in sample}
    config_by_id = {row["id"]: row for row in config["queries"]}
    result_by_id = {row["id"]: row for row in results["queries"]}

    if len(sample) != 5_000 or len(sample_by_id) != 5_000:
        raise RuntimeError("STEP 9 표본이 고유한 5,000곡이 아닙니다.")
    if set(config_by_id) != set(result_by_id) or len(config_by_id) != 30:
        raise RuntimeError("STEP 23 설정과 결과의 30개 query_id가 일치하지 않습니다.")
    if results["sample"]["sha256"] != sha256_file(args.sample):
        raise RuntimeError("STEP 23 결과의 sample SHA-256이 현재 표본과 다릅니다.")

    query_audits: list[dict[str, Any]] = []
    overlap_distribution: Counter[int] = Counter()
    a_literal_rows = 0
    b_literal_rows = 0
    a_hangul_rows = 0
    b_hangul_rows = 0
    a_term_matches = 0
    a_nonboundary_term_matches = 0
    a_full_tie_queries = 0
    for query in results["queries"]:
        config_row = config_by_id[query["id"]]
        a_rows = query["methods"]["A"]
        b_rows = query["methods"]["B"]
        if len(a_rows) != 5 or len(b_rows) != 5:
            raise RuntimeError(f"Top-5 누락: {query['id']}")
        a_ids = {row["song_id"] for row in a_rows}
        b_ids = {row["song_id"] for row in b_rows}
        if not (a_ids | b_ids).issubset(sample_by_id):
            raise RuntimeError(f"표본 밖 ID: {query['id']}")
        overlap = len(a_ids & b_ids)
        overlap_distribution[overlap] += 1
        a_scores = [int(row["keyword_score"]) for row in a_rows]
        if len(set(a_scores)) == 1:
            a_full_tie_queries += 1

        a_literal = 0
        b_literal = 0
        a_korean = 0
        b_korean = 0
        query_nonboundary = 0
        for method, ranking in (("A", a_rows), ("B", b_rows)):
            for row in ranking:
                song = sample_by_id[row["song_id"]]
                text = f"{song['title']} {song['tags']}"
                matches = matched_terms(config_row["keyword_terms"], text)
                if matches:
                    if method == "A":
                        a_literal += 1
                    else:
                        b_literal += 1
                if method == "A":
                    a_term_matches += len(matches)
                    nonboundary = sum(not boundary_match(term, text) for term in matches)
                    a_nonboundary_term_matches += nonboundary
                    query_nonboundary += nonboundary
                if HANGUL_RE.search(text):
                    if method == "A":
                        a_korean += 1
                    else:
                        b_korean += 1
        a_literal_rows += a_literal
        b_literal_rows += b_literal
        a_hangul_rows += a_korean
        b_hangul_rows += b_korean
        similarities = [float(row["similarity"]) for row in b_rows]
        query_audits.append({
            "id": query["id"],
            "query": query["query"],
            "type": query["type"],
            "overlap_count": overlap,
            "overlap_ratio": round(overlap / 5, 4),
            "A_literal_evidence_rows": a_literal,
            "B_literal_evidence_rows": b_literal,
            "A_full_top5_score_tie": len(set(a_scores)) == 1,
            "A_nonboundary_term_matches": query_nonboundary,
            "A_hangul_metadata_rows": a_korean,
            "B_hangul_metadata_rows": b_korean,
            "B_similarity_top1": round(max(similarities), 6),
            "B_similarity_top5": round(min(similarities), 6),
        })

    all_result_ids = {
        row["song_id"]
        for query in results["queries"]
        for ranking in query["methods"].values()
        for row in ranking
    }
    all_queries_have_hangul = all(HANGUL_RE.search(row["query"]) for row in config["queries"])
    mixed_ascii_queries = [row["id"] for row in config["queries"] if HANGUL_RE.search(row["query"]) and re.search(r"[A-Za-z]", row["query"])]
    audit = {
        "schema_version": 1,
        "status": "step23_readonly_fairness_audit",
        "sample": {
            "count": 5_000,
            "unique_ids": len(sample_by_id),
            "sha256": sha256_file(args.sample),
        },
        "same_population": all_result_ids.issubset(sample_by_id),
        "same_document_fields": ["title", "tags"],
        "query_processing": {
            "A": "fixed bilingual keyword terms; Unicode casefold substring; title hit x3 plus tag hit x1; positive matches only",
            "B": "raw natural-language query with query prefix; normalized title+tags passage embeddings; cosine similarity",
        },
        "ranking": {
            "A": "score desc, title hits desc, tag hits desc, song_id asc; no fallback; fewer than 5 raises",
            "B": "cosine similarity desc with stable sort over all 5,000; no minimum threshold; artifact/model failure raises",
        },
        "timing_scope": {
            "A": "5,000-row Python scan and sort; excludes sample load and output assembly",
            "B": "query encoding, matrix multiply, stable full sort, hit construction; excludes model/artifact initialization and output assembly",
            "B_initialization_separate_ms": results["timing_ms"]["B_model_initialization"],
        },
        "language_coverage": {
            "english_only_query_count": 0 if all_queries_have_hangul else sum(not HANGUL_RE.search(row["query"]) for row in config["queries"]),
            "all_queries_contain_korean": all_queries_have_hangul,
            "mixed_korean_ascii_query_ids": mixed_ascii_queries,
        },
        "aggregate": {
            "overlap_total": sum(row["overlap_count"] for row in query_audits),
            "overlap_slots": 150,
            "overlap_ratio": round(sum(row["overlap_count"] for row in query_audits) / 150, 4),
            "overlap_query_distribution": dict(sorted(overlap_distribution.items())),
            "A_rows_with_fixed_literal_evidence": a_literal_rows,
            "B_rows_with_fixed_literal_evidence": b_literal_rows,
            "A_hangul_metadata_rows": a_hangul_rows,
            "B_hangul_metadata_rows": b_hangul_rows,
            "A_full_top5_score_tie_queries": a_full_tie_queries,
            "A_term_matches": a_term_matches,
            "A_nonboundary_term_matches": a_nonboundary_term_matches,
        },
        "queries": query_audits,
    }

    pilot_queries = []
    for query_id in PILOT_QUERY_IDS:
        query = result_by_id[query_id]
        pilot_queries.append({
            "id": query["id"],
            "query": query["query"],
            "type": query["type"],
            "selection_reason": {
                "q01_rain_piano": "한국어 상황·악기·분위기",
                "q04_dreamy_night": "추상 분위기와 유일한 A/B 중복 발생 질의",
                "q05_focus_instrumental": "가사 없음이라는 제외 조건",
                "q06_hiphop_rap": "명시적 단순 장르",
                "q08_cinematic_orchestra": "한국어와 영어 장르 태그 연결",
                "q15_korean_fusion": "기존 난이도가 높은 문화·융합 질의",
                "q20_cyberpunk_electronic": "세계관과 분위기 중심",
                "q21_latin_salsa": "비한국어 장르 용어의 한국어 질의",
                "q27_cute_kpop": "K-pop이 포함된 혼합 언어 질의",
                "q28_sleep_lofi": "상황·장르·보컬 제외 조건",
            }[query_id],
            "candidate_count": query["candidate_count"],
            "candidates_blind": query["candidates_blind"],
        })
    pilot = {
        "schema_version": 1,
        "evaluation_id": "step24_ab_relevance_pilot_v1",
        "source_evaluation_id": results["evaluation_id"],
        "seed": config["seed"],
        "sample_sha256": results["sample"]["sha256"],
        "embedding_sha256": results["embeddings"]["sha256"],
        "query_count": len(pilot_queries),
        "candidate_count": sum(row["candidate_count"] for row in pilot_queries),
        "blind_fields_hidden": ["method", "original_rank", "keyword_score", "similarity", "popularity"],
        "human_judgments_present": False,
        "queries": pilot_queries,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "step24_fairness_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "step24_pilot_plan.json").write_text(json.dumps(pilot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "same_population": audit["same_population"],
        "same_document_fields": audit["same_document_fields"],
        "overlap_ratio": audit["aggregate"]["overlap_ratio"],
        "A_literal_rows": a_literal_rows,
        "B_literal_rows": b_literal_rows,
        "A_full_tie_queries": a_full_tie_queries,
        "A_nonboundary_term_matches": a_nonboundary_term_matches,
        "english_only_queries": audit["language_coverage"]["english_only_query_count"],
        "pilot_queries": pilot["query_count"],
        "pilot_candidates": pilot["candidate_count"],
    }, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

