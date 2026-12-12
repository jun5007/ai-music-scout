from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.recommendation import TasteProfile, rerank_candidates, validate_taste_profile


OUTPUT = ROOT / "data" / "processed" / "recommendation" / "step26_local_rule_validation.json"


def _raw(**updates: Any) -> TasteProfile:
    payload: dict[str, list[str]] = {
        "preferred_genres": [],
        "preferred_moods": [],
        "preferred_instruments": [],
        "preferred_vocals": [],
        "listening_contexts": [],
        "excluded_genres": [],
        "excluded_moods": [],
        "excluded_vocals": [],
        "excluded_lyrics": [],
        "optional_conditions": [],
        "disliked_elements": [],
        "unknown_information": [],
    }
    payload.update(updates)
    return TasteProfile(**payload)


CASES: list[dict[str, Any]] = [
    {
        "id": "gpu_regression_female_vocal_jazz",
        "split": "development",
        "query": "여성 보컬은 싫고 잔잔한 재즈 음악을 듣고 싶어.",
        "raw": {"preferred_vocals": ["여성 보컬"], "disliked_elements": ["여성 보컬"]},
        "contains": {"preferred_genres": ["재즈"], "preferred_moods": ["잔잔한"], "excluded_vocals": ["여성 보컬"]},
        "excludes": {"preferred_vocals": ["여성 보컬"]},
    },
    {
        "id": "gpu_regression_negative_scope_fast_rock",
        "split": "development",
        "query": "잔잔한 음악은 싫고 드럼이 강한 빠른 록 음악이 좋아.",
        "raw": {"preferred_moods": ["잔잔한"], "preferred_genres": ["록"]},
        "contains": {"preferred_genres": ["록"], "preferred_moods": ["빠른"], "preferred_instruments": ["드럼"], "excluded_moods": ["잔잔한"]},
        "excludes": {"preferred_moods": ["잔잔한"]},
    },
    {
        "id": "gpu_regression_optional_lyrics_humming",
        "split": "development",
        "query": "가사는 없어도 되지만 여성 보컬의 허밍은 좋아.",
        "raw": {"excluded_lyrics": ["가사"], "excluded_vocals": ["보컬"]},
        "contains": {"preferred_vocals": ["여성 보컬", "허밍"], "optional_conditions": ["가사 없음 허용"]},
        "excludes": {"excluded_lyrics": ["가사"], "excluded_vocals": ["보컬"]},
    },
    {
        "id": "gpu_regression_study_instrumental",
        "split": "development",
        "query": "공부할 때 듣기 좋은 잔잔한 피아노 연주곡을 추천해 줘. 보컬이 없는 음악이면 좋겠어.",
        "raw": {},
        "contains": {"preferred_moods": ["잔잔한"], "preferred_instruments": ["피아노"], "listening_contexts": ["공부할 때"], "excluded_vocals": ["보컬"]},
        "excludes": {"excluded_lyrics": ["가사"]},
    },
    {
        "id": "gpu_regression_no_lyrics",
        "split": "development",
        "query": "가사가 없는 조용한 음악을 추천해 줘.",
        "raw": {},
        "contains": {"preferred_moods": ["조용한"], "excluded_lyrics": ["가사"]},
        "excludes": {"excluded_vocals": ["보컬"]},
    },
    {
        "id": "gpu_regression_no_human_voice",
        "split": "development",
        "query": "피아노 음악이 좋은데 사람 목소리는 들어가지 않았으면 해.",
        "raw": {},
        "contains": {"preferred_instruments": ["피아노"], "excluded_vocals": ["사람 목소리"]},
        "excludes": {"excluded_lyrics": ["가사"]},
    },
    {
        "id": "structural_validation_gendered_vocals",
        "split": "validation",
        "query": "여성 보컬이 없는 밝은 팝을 추천해 줘. 남성 보컬은 괜찮아.",
        "raw": {"preferred_vocals": ["여성 보컬"]},
        "contains": {"preferred_genres": ["팝"], "preferred_moods": ["밝은"], "excluded_vocals": ["여성 보컬"], "optional_conditions": ["남성 보컬 허용"]},
        "excludes": {"preferred_vocals": ["여성 보컬"]},
    },
    {
        "id": "structural_validation_optional_vocal_explicit_lyrics",
        "split": "validation",
        "query": "보컬은 있어도 괜찮지만 욕설이 들어간 가사는 제외해 줘.",
        "raw": {"excluded_vocals": ["보컬"]},
        "contains": {"excluded_lyrics": ["욕설", "가사"], "optional_conditions": ["보컬 허용"]},
        "excludes": {"excluded_vocals": ["보컬"]},
    },
]


def _evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    raw = _raw(**case["raw"])
    profile, diagnostics = validate_taste_profile(raw, case["query"], raw.model_dump())
    checks: list[dict[str, Any]] = []
    for mode in ("contains", "excludes"):
        for field, expected in case[mode].items():
            actual = list(getattr(profile, field))
            for value in expected:
                passed = value in actual if mode == "contains" else value not in actual
                checks.append({"mode": mode, "field": field, "value": value, "passed": passed})
    return {
        "id": case["id"],
        "split": case["split"],
        "query": case["query"],
        "all_checks_passed": all(check["passed"] for check in checks),
        "checks": checks,
        "validated_profile": profile.model_dump(),
        "changes": diagnostics["changes"],
        "conflicts": diagnostics["conflicts"],
    }


def _candidate(song_id: str, tags: str, similarity: float) -> tuple[dict[str, Any], float]:
    return ({
        "song_id": song_id,
        "title": song_id,
        "tags": [tags],
        "raw_tags": tags,
        "creator_id": f"creator-{song_id}",
        "creator_name": "Fixture Creator",
    }, similarity)


def _ranking_checks() -> list[dict[str, Any]]:
    no_vocal, _ = validate_taste_profile(
        _raw(), "잔잔한 피아노 음악이 좋아. 보컬이 없는 음악이면 좋겠어."
    )
    no_vocal_ranked = rerank_candidates([
        _candidate("female", "soft piano female singer", 0.95),
        _candidate("unknown", "soft piano", 0.90),
    ], no_vocal, 5)

    calm, _ = validate_taste_profile(_raw(), "잔잔한 음악을 듣고 싶어.")
    soft_ranked = rerank_candidates([
        _candidate("trumpet", "START WITH SOFT TRUMPET, synthwave", 0.90),
        _candidate("calm", "a calm atmosphere", 0.89),
    ], calm, 5)
    soft_by_id = {item.song["song_id"]: item for item in soft_ranked}

    fast, _ = validate_taste_profile(
        _raw(), "운동할 때 신나는 빠른 록 음악이 좋아. 느린 곡은 싫어."
    )
    fast_ranked = rerank_candidates([
        _candidate("slow", "melancholic post-punk slow", 0.96),
        _candidate("rock", "energetic fast rock guitar", 0.90),
    ], fast, 5)
    return [
        {"id": "explicit_female_vocal_conflict_filtered", "passed": [item.song["song_id"] for item in no_vocal_ranked] == ["unknown"]},
        {"id": "missing_vocal_tag_not_treated_as_proof", "passed": "unknown" in [item.song["song_id"] for item in no_vocal_ranked]},
        {"id": "soft_trumpet_not_calm_boost", "passed": soft_by_id["trumpet"].preference_boost == 0.0},
        {"id": "explicit_calm_atmosphere_boosted", "passed": soft_by_id["calm"].preference_boost == 0.025},
        {"id": "explicit_slow_conflict_filtered", "passed": [item.song["song_id"] for item in fast_ranked] == ["rock"]},
    ]


def main() -> int:
    started = time.perf_counter()
    cases = [_evaluate_case(case) for case in CASES]
    ranking = _ranking_checks()
    constraint_checks = [check for case in cases for check in case["checks"]]
    payload = {
        "stage": "STEP 26 local deterministic validation",
        "real_qwen_executed": False,
        "real_e5_executed": False,
        "database_modified": False,
        "case_count": len(cases),
        "development_case_count": sum(case["split"] == "development" for case in cases),
        "validation_case_count": sum(case["split"] == "validation" for case in cases),
        "scenario_pass_count": sum(case["all_checks_passed"] for case in cases),
        "constraint_check_count": len(constraint_checks),
        "constraint_check_pass_count": sum(check["passed"] for check in constraint_checks),
        "ranking_check_count": len(ranking),
        "ranking_check_pass_count": sum(check["passed"] for check in ranking),
        "cases": cases,
        "ranking_checks": ranking,
        "elapsed_ms": round((time.perf_counter() - started) * 1_000, 3),
        "interpretation_limit": (
            "고정 회귀 요구사항의 결정적 검증 결과이며 실제 Qwen 정확도, 사람 추천 만족도, "
            "GPU 성능 또는 전체 자연어 일반화 성능이 아니다."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in (
        "case_count", "scenario_pass_count", "constraint_check_count",
        "constraint_check_pass_count", "ranking_check_count", "ranking_check_pass_count",
        "elapsed_ms", "real_qwen_executed", "real_e5_executed",
    )}, ensure_ascii=False, indent=2))
    print(f"output={OUTPUT}")
    return 0 if (
        payload["scenario_pass_count"] == payload["case_count"]
        and payload["constraint_check_pass_count"] == payload["constraint_check_count"]
        and payload["ranking_check_pass_count"] == payload["ranking_check_count"]
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
