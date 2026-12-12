"""Prepare a deterministic 30-song manual lyrics review pilot.

Reads the catalog and STEP 9 sample without modifying them. The manifest never
contains source_prompt text; it stores only a SHA-256 and structural features.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from step21_lyrics_audit import prompt_features


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "processed" / "suno_catalog.sqlite"
SAMPLE = ROOT / "data" / "processed" / "semantic_pilot" / "sample.jsonl"
OUTPUT_DIR = ROOT / "data" / "processed" / "lyrics_review"
SEED = 20261118
QUOTAS = {
    "lyrics_marker": 6,
    "lyrics_unmarked": 4,
    "instrumental_marker_only": 3,
    "instrumental_explicit": 3,
    "mixed_instrumental_conflict": 4,
    "mixed_instruction": 4,
    "unknown_ambiguous": 3,
    "unknown_taglike": 3,
}
STRATUM = {
    "lyrics_marker": "lyrics_candidate",
    "lyrics_unmarked": "lyrics_candidate",
    "instrumental_marker_only": "instrumental_candidate",
    "instrumental_explicit": "instrumental_candidate",
    "mixed_instrumental_conflict": "mixed_or_conflicting",
    "mixed_instruction": "mixed_or_conflicting",
    "unknown_ambiguous": "unknown",
    "unknown_taglike": "unknown",
}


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


def subgroup(feature: dict) -> str | None:
    if feature["instrumental_lyric_conflict"]:
        return "mixed_instrumental_conflict"
    if feature["mixed_marker_and_instruction"]:
        return "mixed_instruction"
    if feature["category"] == "marker_with_body":
        return "lyrics_marker"
    if feature["category"] == "unmarked_multiline_candidate" and not feature["explicit_instrumental"]:
        return "lyrics_unmarked"
    if feature["category"] == "marker_without_sufficient_body" and feature["explicit_instrumental"]:
        return "instrumental_marker_only"
    if feature["category"] == "explicit_instrumental_without_lyric_body":
        return "instrumental_explicit"
    if feature["category"] == "ambiguous":
        return "unknown_ambiguous"
    if feature["category"] == "instruction_or_tag_like":
        return "unknown_taglike"
    return None


def length_bucket(char_count: int) -> str:
    if char_count < 400:
        return "short"
    if char_count <= 1_200:
        return "medium"
    return "long"


def reason_for(group: str, feature: dict) -> str:
    marker_text = ", ".join(feature["marker_names"][:5]) or "없음"
    reasons = {
        "lyrics_marker": f"섹션 표식({marker_text}) 뒤 충분한 다중행 본문",
        "lyrics_unmarked": "정규 섹션 표식은 없지만 충분한 길이의 다중행 본문",
        "instrumental_marker_only": f"기악 표식({marker_text})이 있고 충분한 가사 본문은 미검출",
        "instrumental_explicit": "기악·보컬 없음 신호가 있고 충분한 가사 본문은 미검출",
        "mixed_instrumental_conflict": "충분한 본문과 기악 신호가 동시에 검출",
        "mixed_instruction": f"충분한 표식 본문과 생성 지시 신호 {feature['instruction_hits']}개가 함께 검출",
        "unknown_ambiguous": "표식·기악·명확한 지시 규칙으로 판정하기 어려움",
        "unknown_taglike": "짧은 텍스트 또는 쉼표 중심 태그·지시문 형태",
    }
    return reasons[group]


def stable_rank(group: str, song_id: str) -> str:
    return hashlib.sha256(f"{SEED}|{group}|{song_id}".encode("utf-8")).hexdigest()


def choose(candidates: list[dict], group: str, count: int, used_creators: set[str]) -> list[dict]:
    ordered = sorted(candidates, key=lambda row: stable_rank(group, row["song_id"]))
    selected: list[dict] = []
    desired = [(True, "medium"), (False, "short"), (False, "long")]
    for want_ko, want_length in desired:
        if len(selected) >= count:
            break
        match = next((row for row in ordered if row not in selected and row["creator_id"] not in used_creators and bool(row["ko_candidate"]) == want_ko and row["length_bucket"] == want_length), None)
        if match:
            selected.append(match)
            used_creators.add(match["creator_id"])
    for row in ordered:
        if len(selected) >= count:
            break
        if row in selected or row["creator_id"] in used_creators:
            continue
        selected.append(row)
        used_creators.add(row["creator_id"])
    if len(selected) < count:
        for row in ordered:
            if len(selected) >= count:
                break
            if row not in selected:
                selected.append(row)
    if len(selected) != count:
        raise RuntimeError(f"Insufficient candidates for {group}: {len(selected)}/{count}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    sample_rows = [json.loads(line) for line in args.sample.read_text(encoding="utf-8").splitlines()]
    sample_by_id = {row["song_id"]: row for row in sample_rows}
    if len(sample_rows) != 5_000 or len(sample_by_id) != 5_000:
        raise RuntimeError("STEP 9 sample must contain 5,000 unique songs")

    prompt_by_id: dict[str, str] = {}
    ids = list(sample_by_id)
    with readonly_connection(args.catalog) as connection:
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            query = f"SELECT song_id, source_prompt FROM songs WHERE song_id IN ({placeholders})"
            prompt_by_id.update({song_id: prompt or "" for song_id, prompt in connection.execute(query, chunk)})
    if len(prompt_by_id) != 5_000:
        raise RuntimeError("Not all STEP 9 sample IDs exist in the catalog")

    pools: dict[str, list[dict]] = defaultdict(list)
    for song_id, meta in sample_by_id.items():
        prompt = prompt_by_id[song_id]
        feature = prompt_features(prompt)
        group = subgroup(feature)
        if group is None:
            continue
        record = {
            "song_id": song_id,
            "title": meta["title"],
            "creator_id": meta["creator_id"],
            "creator_name": meta["creator_name"],
            "tags": meta["tags"],
            "ko_candidate": bool(meta["ko_candidate"]),
            "genre_bucket": meta["genre_bucket"],
            "selection_stratum": STRATUM[group],
            "selection_subgroup": group,
            "auto_category": feature["category"],
            "auto_reason": reason_for(group, feature),
            "marker_names": feature["marker_names"],
            "prompt_char_count": feature["char_count"],
            "prompt_line_count": feature["line_count"],
            "body_line_count": feature["body_line_count"],
            "body_token_count": feature["body_token_count"],
            "instruction_hits": feature["instruction_hits"],
            "explicit_instrumental": feature["explicit_instrumental"],
            "source_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "length_bucket": length_bucket(feature["char_count"]),
        }
        pools[group].append(record)

    selected: list[dict] = []
    used_creators: set[str] = set()
    for group, quota in QUOTAS.items():
        selected.extend(choose(pools[group], group, quota, used_creators))
    selected.sort(key=lambda row: (list(STRATUM.values()).index(row["selection_stratum"]), row["selection_subgroup"], stable_rank(row["selection_subgroup"], row["song_id"])))
    for index, row in enumerate(selected, 1):
        row["review_order"] = index
        row["auto_lyrics_prediction"] = "yes" if row["selection_stratum"] in {"lyrics_candidate", "mixed_or_conflicting"} else "no"
        row["auto_instrumental_prediction"] = "yes" if row["selection_stratum"] == "instrumental_candidate" else "no"
        row["auto_mixed_prediction"] = "yes" if row["selection_stratum"] == "mixed_or_conflicting" else "no"

    output = {
        "schema_version": 1,
        "status": "prepared_unreviewed",
        "seed": SEED,
        "sample_size": 5_000,
        "selected_count": len(selected),
        "quotas": QUOTAS,
        "stratum_counts": dict(Counter(row["selection_stratum"] for row in selected)),
        "unique_creators": len({row["creator_id"] for row in selected}),
        "ko_candidate_count": sum(row["ko_candidate"] for row in selected),
        "source_prompt_included": False,
        "human_labels_filled": False,
        "sample_sha256": sha256_file(args.sample),
        "records": selected,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "step22_selection_manifest.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("status", "seed", "selected_count", "stratum_counts", "unique_creators", "ko_candidate_count", "source_prompt_included")}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
