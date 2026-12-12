"""Score STEP 23 only when all Top-5 results have numeric human judgments."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "processed" / "step23_evaluation"


def dcg(scores: list[int]) -> float:
    return sum((2**score - 1) / math.log2(index + 2) for index, score in enumerate(scores))


def method_metrics(ranking: list[dict[str, Any]], judgments: dict[str, Any]) -> dict[str, Any]:
    values = [judgments.get(row["song_id"]) for row in ranking]
    complete = len(values) == 5 and all(isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 3 for value in values)
    if not complete:
        return {"complete": False, "reason": "Top-5 전체에 숫자 0~3 사람 평가가 필요함"}
    scores = [int(value) for value in values]
    ideal = dcg(sorted(scores, reverse=True))
    return {
        "complete": True,
        "precision_at_5": round(sum(score >= 2 for score in scores) / 5, 4),
        "ndcg_at_5": round(dcg(scores) / ideal, 4) if ideal else 0.0,
        "graded_relevance": scores,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=EVAL_DIR / "step23_ab_results.json")
    parser.add_argument("--ratings", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=EVAL_DIR / "step23_metrics.json")
    args = parser.parse_args()

    ratings_path = args.ratings or (
        EVAL_DIR / "step23_ratings.json"
        if (EVAL_DIR / "step23_ratings.json").is_file()
        else EVAL_DIR / "step23_ratings_template.json"
    )
    results = json.loads(args.results.read_text(encoding="utf-8"))
    ratings = json.loads(ratings_path.read_text(encoding="utf-8"))
    if ratings.get("evaluation_id") != results.get("evaluation_id"):
        raise RuntimeError("평가 결과와 점수 파일의 evaluation_id가 다릅니다.")
    scored_queries = []
    completed = {"A": 0, "B": 0, "C": 0}
    for query in results["queries"]:
        judgments = ratings.get("judgments", {}).get(query["id"], {})
        allowed = {row["song_id"] for row in query["candidates_blind"]}
        if not set(judgments).issubset(allowed):
            raise RuntimeError(f"평가 후보 밖 ID가 있습니다: {query['id']}")
        methods = {}
        for condition, ranking in query["methods"].items():
            metrics = method_metrics(ranking, judgments)
            methods[condition] = metrics
            if metrics["complete"]:
                completed[condition] += 1
        scored_queries.append({
            "id": query["id"],
            "query": query["query"],
            "methods": methods,
            "overlap_ab_ratio": round(query["overlap_ab_count"] / 5, 4),
        })
    paired_ab = [row for row in scored_queries if all(row["methods"].get(condition, {}).get("complete") for condition in ("A", "B"))]
    paired_abc = [row for row in scored_queries if all(row["methods"].get(condition, {}).get("complete") for condition in ("A", "B", "C"))]

    def aggregate(rows: list[dict[str, Any]], conditions: tuple[str, ...]) -> dict[str, Any]:
        if not rows:
            return {"available": False, "completed_queries": 0}
        return {
            "available": True,
            "completed_queries": len(rows),
            "conditions": {
                condition: {
                    "mean_precision_at_5": round(statistics.fmean(row["methods"][condition]["precision_at_5"] for row in rows), 4),
                    "mean_ndcg_at_5": round(statistics.fmean(row["methods"][condition]["ndcg_at_5"] for row in rows), 4),
                }
                for condition in conditions
            },
        }

    output = {
        "schema_version": 1,
        "evaluation_id": results["evaluation_id"],
        "metric_definition": {
            "relevant": "human score >= 2",
            "precision_at_5": "relevant results / 5",
            "ndcg_at_5": "graded relevance 0-3; IDCG from the same method Top-5",
            "unrated_or_unjudgeable": "not converted to zero; method remains incomplete",
        },
        "completed_query_counts": completed,
        "metrics_available": any(completed.values()),
        "paired_ab": aggregate(paired_ab, ("A", "B")),
        "paired_abc": aggregate(paired_abc, ("A", "B", "C")),
        "queries": scored_queries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"metrics_available": output["metrics_available"], "completed_query_counts": completed}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

