"""Build the deterministic blind evaluation pool without recomputing embeddings."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.database import songs_by_ids  # noqa: E402


CONFIG_PATH = ROOT / "config" / "step11_evaluation_queries.json"
PILOT_DIR = ROOT / "data" / "processed" / "semantic_pilot"
OUTPUT_DIR = ROOT / "data" / "processed" / "evaluation"
PLAN_PATH = OUTPUT_DIR / "step11_plan.json"


def stable_seed(seed: int, query_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{query_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def keyword_top_five(sample: list[dict], terms: list[str]) -> list[dict]:
    ranked: list[tuple[int, int, int, str, dict]] = []
    normalized_terms = [term.casefold() for term in terms]
    for song in sample:
        title = str(song["title"]).casefold()
        tags = str(song["tags"]).casefold()
        title_hits = sum(term in title for term in normalized_terms)
        tag_hits = sum(term in tags for term in normalized_terms)
        score = title_hits * 3 + tag_hits
        if score > 0:
            ranked.append((score, title_hits, tag_hits, str(song["song_id"]), song))
    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    if len(ranked) < 5:
        raise RuntimeError(f"키워드 후보가 5곡 미만입니다: {len(ranked)}")
    return [
        {"song_id": item[4]["song_id"], "rank": rank, "keyword_score": item[0]}
        for rank, item in enumerate(ranked[:5], start=1)
    ]


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    sample = [
        json.loads(line)
        for line in (PILOT_DIR / "sample.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample_by_id = {row["song_id"]: row for row in sample}
    comparison = json.loads(
        (PILOT_DIR / "comparison_results.json").read_text(encoding="utf-8")
    )
    comparison_by_query = {row["query"]: row for row in comparison}
    pilot_metadata = json.loads(
        (PILOT_DIR / "run_metadata.json").read_text(encoding="utf-8")
    )
    if len(sample) != 5_000 or len(sample_by_id) != 5_000:
        raise RuntimeError("STEP 9 표본이 고유한 5,000곡이 아닙니다.")

    query_plans: list[dict] = []
    all_candidate_ids: set[str] = set()
    for item in config["queries"]:
        prior = comparison_by_query.get(item["query"])
        if prior is None or len(prior["semantic"]) < 5:
            raise RuntimeError(f"저장된 AI Top-5가 없습니다: {item['id']}")
        semantic = [
            {"song_id": row["song_id"], "rank": rank, "similarity": row["score"]}
            for rank, row in enumerate(prior["semantic"][:5], start=1)
        ]
        keyword = keyword_top_five(sample, item["keyword_terms"])
        union_ids = list(dict.fromkeys(
            [row["song_id"] for row in keyword] + [row["song_id"] for row in semantic]
        ))
        if not set(union_ids).issubset(sample_by_id):
            raise RuntimeError(f"5,000곡 표본 밖의 후보가 있습니다: {item['id']}")
        random.Random(stable_seed(config["seed"], item["id"])).shuffle(union_ids)
        candidates = [
            {
                "song_id": song_id,
                "title": sample_by_id[song_id]["title"],
                "tags": sample_by_id[song_id]["tags"],
            }
            for song_id in union_ids
        ]
        db_rows = songs_by_ids(union_ids)
        if len(db_rows) != len(union_ids):
            raise RuntimeError(f"DB 연결에 실패한 후보가 있습니다: {item['id']}")
        all_candidate_ids.update(union_ids)
        query_plans.append(
            {
                "id": item["id"],
                "query": item["query"],
                "type": item["type"],
                "selection_reason": item["selection_reason"],
                "keyword_terms": item["keyword_terms"],
                "methods": {"keyword": keyword, "semantic": semantic},
                "candidates": candidates,
                "candidate_count": len(candidates),
                "overlap_count": len(set(row["song_id"] for row in keyword) & set(row["song_id"] for row in semantic)),
            }
        )

    plan = {
        "version": 1,
        "evaluation_id": "step11_metadata_relevance_v1",
        "seed": config["seed"],
        "scope": config["scope"],
        "sample_size": len(sample),
        "sample_sha256": pilot_metadata["sample_sha256"],
        "embedding_sha256": pilot_metadata["embedding_sha256"],
        "model_id": pilot_metadata["model"]["model_id"],
        "model_revision": pilot_metadata["model"]["revision"],
        "query_count": len(query_plans),
        "unique_candidate_count": len(all_candidate_ids),
        "blind_fields_hidden": ["method", "original_rank", "similarity", "keyword_score", "popularity"],
        "queries": query_plans,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLAN_PATH.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "plan": str(PLAN_PATH),
        "sample_size": plan["sample_size"],
        "query_count": plan["query_count"],
        "unique_candidate_count": plan["unique_candidate_count"],
        "candidate_counts": {row["id"]: row["candidate_count"] for row in query_plans},
        "overlap_counts_hidden": {row["id"]: row["overlap_count"] for row in query_plans},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
