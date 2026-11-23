"""Evaluate ten fixed STEP 14 scenarios without inventing relevance scores."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from app.database import songs_by_ids
from app.recommendation import recommendation_service
from app.semantic_search import semantic_service


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "processed" / "recommendation"
SCENARIOS = [
    "퇴근하고 밤에 들을 잔잔한 피아노 음악이 좋아. 강렬한 록은 싫어.",
    "운동할 때 에너지 넘치는 전자 댄스 음악을 원해. 느리고 우울한 곡은 피하고 싶어.",
    "조용한 카페에서 집중할 가사 없는 재즈와 앰비언트 음악을 추천해 줘.",
    "비 오는 새벽에 혼자 들을 몽환적이고 차분한 여성 보컬 음악이 좋아.",
    "친구들과 파티할 때 신나는 힙합과 랩을 듣고 싶지만 발라드는 싫어.",
    "웅장한 영화 장면 같은 오케스트라와 현악기 음악을 찾고 있어.",
    "아침 산책에 어울리는 밝고 편안한 어쿠스틱 기타 음악이 좋아.",
    "빠르고 강렬한 메탈과 하드 록을 좋아해. 잔잔한 피아노는 원하지 않아.",
    "잠들기 전에 들을 부드러운 로파이 음악을 원해. 보컬은 없어도 좋아.",
    "한국어 느낌의 감성적인 K-pop 여성 보컬을 듣고 싶고 트랩은 피하고 싶어.",
]


def server_rss_mib() -> float | None:
    pid_path = OUTPUT_DIR / "llama_server.pid"
    try:
        return round(psutil.Process(int(pid_path.read_text(encoding="ascii"))).memory_info().rss / 2**20, 2)
    except (OSError, ValueError, psutil.Error):
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "step14_evaluation.json")
    args = parser.parse_args()
    status = recommendation_service.status()
    if not status["available"]:
        raise SystemExit("로컬 LLM 또는 STEP 9 의미 검색이 준비되지 않았습니다.")
    results = []
    for index, text in enumerate(SCENARIOS, start=1):
        started = time.perf_counter()
        result = recommendation_service.recommend(text, limit=8)
        ids = [song["song_id"] for song in result["songs"]]
        actual = songs_by_ids(ids)
        profile = result["profile"]
        disliked = [item.casefold() for item in profile["disliked_elements"]]
        personalized_dislike_hits = sum(
            any(term in f"{song['title']} {song['raw_tags']}".casefold() for term in disliked)
            for song in result["songs"]
        )
        baseline = semantic_service.search(result["retrieval_query"], page=1, page_size=8)
        baseline_rows = songs_by_ids([hit.song_id for hit in baseline.hits])
        baseline_dislike_hits = sum(
            any(term in f"{song['title']} {song['raw_tags']}".casefold() for term in disliked)
            for song in baseline_rows.values()
        )
        evidence_valid = all(
            all(term.casefold() in f"{song['title']} {song['raw_tags']}".casefold() for term in song["evidence_terms"])
            for song in result["songs"]
        )
        results.append({
            "scenario": index, "input": text, "profile": profile,
            "schema_valid": True, "all_ids_in_database": len(actual) == len(ids),
            "unique_ids": len(ids) == len(set(ids)), "evidence_grounded": evidence_valid,
            "baseline_top8_dislike_hits": baseline_dislike_hits,
            "personalized_top8_dislike_hits": personalized_dislike_hits,
            "song_ids": ids, "timing_ms": result["timing_ms"],
            "wall_time_ms": round((time.perf_counter() - started) * 1_000, 3),
        })
        print(f"[{index:02d}/10] {result['timing_ms']['total'] / 1000:.1f}초 · DB ID {len(actual)}/{len(ids)}")
    totals = [row["timing_ms"]["total"] for row in results]
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_scope": "metadata-grounded functional validation; no human relevance score",
        "scenario_count": len(results), "server_rss_mib_after": server_rss_mib(),
        "timing_ms": {"median_total": round(statistics.median(totals), 3), "max_total": round(max(totals), 3)},
        "all_schema_valid": all(row["schema_valid"] for row in results),
        "all_ids_in_database": all(row["all_ids_in_database"] for row in results),
        "all_explanations_grounded": all(row["evidence_grounded"] for row in results),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
