"""Prepare STEP 23 A/B retrieval and a future Condition C interface.

Condition A is the fixed bilingual keyword baseline. Condition B reuses the
existing STEP 9 E5 model and embeddings. Condition C is accepted only from an
explicit result file and is never fabricated by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.database import DB_PATH
from app.semantic_search import SemanticSearchService
from scripts.step11_prepare_evaluation import keyword_top_five


CONFIG = ROOT / "config" / "step23_evaluation_queries.json"
SEMANTIC_DIR = ROOT / "data" / "processed" / "semantic_pilot"
OUTPUT_DIR = ROOT / "data" / "processed" / "step23_evaluation"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sample(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stable_seed(seed: int, query_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{query_id}".encode("utf-8")).digest()[:8], "big")


def validate_catalog_ids(song_ids: list[str]) -> int:
    found: set[str] = set()
    uri = DB_PATH.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        for start in range(0, len(song_ids), 500):
            chunk = song_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            found.update(row[0] for row in connection.execute(
                f"SELECT song_id FROM songs WHERE song_id IN ({placeholders})", chunk
            ))
    if found != set(song_ids):
        raise RuntimeError(f"카탈로그 연결 실패: {len(set(song_ids) - found)}곡")
    return len(found)


def validate_condition_c(
    path: Path,
    *,
    expected_queries: list[dict[str, Any]],
    sample_by_id: dict[str, dict[str, Any]],
    sample_sha256: str,
    embedding_sha256: str,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("condition") != "C":
        raise RuntimeError("C 결과의 schema_version 또는 condition이 올바르지 않습니다.")
    if payload.get("sample_sha256") != sample_sha256 or payload.get("embedding_sha256") != embedding_sha256:
        raise RuntimeError("C 결과가 STEP 9 고정 표본·임베딩과 일치하지 않습니다.")
    queries = payload.get("queries")
    if not isinstance(queries, list) or len(queries) != len(expected_queries):
        raise RuntimeError("C 결과는 동일한 30개 질의를 포함해야 합니다.")
    by_id = {row.get("query_id"): row for row in queries}
    expected_ids = {row["id"] for row in expected_queries}
    if set(by_id) != expected_ids:
        raise RuntimeError("C 결과의 query_id 집합이 STEP 23 질의와 다릅니다.")
    for expected in expected_queries:
        row = by_id[expected["id"]]
        if row.get("query") != expected["query"]:
            raise RuntimeError(f"C 질의 원문 불일치: {expected['id']}")
        results = row.get("results")
        if not isinstance(results, list) or len(results) != 5:
            raise RuntimeError(f"C Top-5가 없습니다: {expected['id']}")
        ids = [item.get("song_id") for item in results]
        if len(set(ids)) != 5 or not set(ids).issubset(sample_by_id):
            raise RuntimeError(f"C 결과에 중복 또는 표본 밖 ID가 있습니다: {expected['id']}")
        if [item.get("rank") for item in results] != [1, 2, 3, 4, 5]:
            raise RuntimeError(f"C 순위가 1~5가 아닙니다: {expected['id']}")
        for item in results:
            if not str(item.get("recommendation_reason", "")).strip():
                raise RuntimeError(f"C 추천 근거가 비었습니다: {expected['id']}")
            evidence = item.get("evidence_terms")
            metadata = f"{sample_by_id[item['song_id']]['title']} {sample_by_id[item['song_id']]['tags']}".casefold()
            if not isinstance(evidence, list) or not evidence or any(str(term).casefold() not in metadata for term in evidence):
                raise RuntimeError(f"C 추천 근거가 제목·태그와 일치하지 않습니다: {expected['id']}")
    return payload


def timing_summary(values: list[float]) -> dict[str, float]:
    return {
        "median": round(float(statistics.median(values)), 3),
        "min": round(float(min(values)), 3),
        "max": round(float(max(values)), 3),
        "mean": round(float(statistics.fmean(values)), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--semantic-dir", type=Path, default=SEMANTIC_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--condition-c", type=Path, default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    queries = config.get("queries", [])
    if len(queries) != 30 or len({row["id"] for row in queries}) != 30:
        raise RuntimeError("STEP 23은 고유한 평가 질의 30개가 필요합니다.")

    sample_path = args.semantic_dir / "sample.jsonl"
    embedding_path = args.semantic_dir / "embeddings.npy"
    metadata_path = args.semantic_dir / "run_metadata.json"
    sample = load_sample(sample_path)
    sample_by_id = {str(row["song_id"]): row for row in sample}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    sample_hash = sha256_file(sample_path)
    embedding_hash = sha256_file(embedding_path)
    if len(sample) != 5_000 or len(sample_by_id) != 5_000:
        raise RuntimeError("STEP 9 표본이 고유한 5,000곡이 아닙니다.")
    if sample_hash != metadata.get("sample_sha256") or embedding_hash != metadata.get("embedding_sha256"):
        raise RuntimeError("STEP 9 표본 또는 임베딩 SHA-256이 manifest와 다릅니다.")
    matrix = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (5_000, 384) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise RuntimeError("STEP 9 임베딩 shape, dtype 또는 유한값 검증에 실패했습니다.")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.allclose(norms, 1.0, atol=2e-6):
        raise RuntimeError("STEP 9 임베딩이 단위 벡터로 정규화되지 않았습니다.")
    catalog_linked = validate_catalog_ids(list(sample_by_id))

    service = SemanticSearchService(semantic_dir=args.semantic_dir)
    rss_before = psutil.Process().memory_info().rss / 2**20
    initialization_ms = service.initialize()
    rss_after_init = psutil.Process().memory_info().rss / 2**20

    c_payload = None
    if args.condition_c is not None:
        c_payload = validate_condition_c(
            args.condition_c,
            expected_queries=queries,
            sample_by_id=sample_by_id,
            sample_sha256=sample_hash,
            embedding_sha256=embedding_hash,
        )
    c_by_id = {row["query_id"]: row for row in c_payload["queries"]} if c_payload else {}

    output_queries: list[dict[str, Any]] = []
    ratings: dict[str, dict[str, None]] = {}
    keyword_times: list[float] = []
    semantic_times: list[float] = []
    all_candidate_ids: set[str] = set()
    for index, item in enumerate(queries, start=1):
        started = time.perf_counter()
        keyword = keyword_top_five(sample, item["keyword_terms"])
        keyword_ms = (time.perf_counter() - started) * 1_000
        semantic_page = service.search(item["query"], page=1, page_size=5)
        semantic = [
            {"song_id": hit.song_id, "rank": hit.rank, "similarity": round(hit.similarity, 6)}
            for hit in semantic_page.hits
        ]
        keyword_times.append(keyword_ms)
        semantic_times.append(semantic_page.search_ms)
        methods: dict[str, Any] = {"A": keyword, "B": semantic}
        if c_payload:
            methods["C"] = c_by_id[item["id"]]["results"]
        union_ids = list(dict.fromkeys(
            result["song_id"] for method in methods.values() for result in method
        ))
        if not set(union_ids).issubset(sample_by_id):
            raise RuntimeError(f"표본 밖 검색 결과가 있습니다: {item['id']}")
        random.Random(stable_seed(config["seed"], item["id"])).shuffle(union_ids)
        candidates = [
            {
                "song_id": song_id,
                "title": sample_by_id[song_id]["title"],
                "tags": sample_by_id[song_id]["tags"],
            }
            for song_id in union_ids
        ]
        ratings[item["id"]] = {song_id: None for song_id in union_ids}
        all_candidate_ids.update(union_ids)
        output_queries.append({
            "id": item["id"],
            "query": item["query"],
            "type": item["type"],
            "keyword_terms": item["keyword_terms"],
            "methods": methods,
            "candidate_count": len(candidates),
            "candidates_blind": candidates,
            "overlap_ab_count": len({row["song_id"] for row in keyword} & {row["song_id"] for row in semantic}),
            "timing_ms": {"A_keyword": round(keyword_ms, 3), "B_semantic": round(semantic_page.search_ms, 3)},
        })
        print(f"[{index:02d}/30] A {keyword_ms:.2f} ms | B {semantic_page.search_ms:.2f} ms | 후보 {len(candidates)}", flush=True)

    output = {
        "schema_version": 1,
        "evaluation_id": "step23_ab_metadata_relevance_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "research_question": "LLM을 결합했을 때 기존 음악 검색보다 사용자 의도에 적합한 결과를 제공할 수 있는가?",
        "scope": config["scope"],
        "query_count": 30,
        "top_k": 5,
        "sample": {
            "count": 5_000,
            "unique_song_ids": 5_000,
            "catalog_linked_ids": catalog_linked,
            "sha256": sample_hash,
        },
        "embeddings": {
            "shape": list(matrix.shape),
            "dtype": str(matrix.dtype),
            "normalized": True,
            "sha256": embedding_hash,
            "row_order_source": "sample.jsonl line order",
            "content_alignment_limit": "shape/hash/order contract verified; per-row semantic content cannot be independently reconstructed without re-embedding",
        },
        "model": {
            "id": metadata["model"]["model_id"],
            "revision": metadata["model"]["revision"],
            "query_prefix": metadata["model"]["query_prefix"],
            "document_prefix": metadata["model"]["document_prefix"],
        },
        "conditions": {
            "A": "fixed bilingual keyword terms over title and tags",
            "B": "multilingual-e5-small cosine similarity over title and tags",
            "C": "not_run" if not c_payload else "validated_external_qwen3_results",
        },
        "timing_ms": {
            "B_model_initialization": round(initialization_ms, 3),
            "A_keyword_30_queries": timing_summary(keyword_times),
            "B_semantic_30_queries": timing_summary(semantic_times),
            "rss_before_mib": round(rss_before, 2),
            "rss_after_initialization_mib": round(rss_after_init, 2),
        },
        "unique_blind_candidate_count": len(all_candidate_ids),
        "human_judgments_present": False,
        "metrics_computed": False,
        "queries": output_queries,
    }
    ratings_template = {
        "schema_version": 1,
        "evaluation_id": output["evaluation_id"],
        "valid_values": [0, 1, 2, 3, "unjudgeable"],
        "judgments": ratings,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "step23_ab_results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "step23_ratings_template.json").write_text(
        json.dumps(ratings_template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "sample_count": 5000,
        "embedding_shape": list(matrix.shape),
        "query_count": 30,
        "condition_c": output["conditions"]["C"],
        "model_initialization_ms": output["timing_ms"]["B_model_initialization"],
        "A_timing_ms": output["timing_ms"]["A_keyword_30_queries"],
        "B_timing_ms": output["timing_ms"]["B_semantic_30_queries"],
        "unique_blind_candidates": output["unique_blind_candidate_count"],
    }, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

