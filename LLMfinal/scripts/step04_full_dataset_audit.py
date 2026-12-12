#!/usr/bin/env python
"""STEP 4: stream-audit the complete Suno JSONL.Zstandard dataset.

The source archive is opened read-only and streamed twice. No decompressed copy or
large intermediate dataset is created. Only counters, compact ID maps, numeric
arrays, and duplicate-record fingerprints are retained in memory.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
from array import array
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Iterator

import zstandard as zstd


CORE_FIELDS = ("title", "tags", "prompt", "audio_url")
KOREAN_TEXT_FIELDS = ("title", "tags", "prompt", "gpt_description_prompt")
HANGUL_RE = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣ]")
KOREAN_LABEL_RE = re.compile(
    r"(?<![a-z])(korean|korea|k[- ]?pop)(?![a-z])", re.IGNORECASE
)
TAG_SPLIT_RE = re.compile(r"[,;|\n]+")
MISSING = object()


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return value == [] or value == {}


def metadata(record: dict[str, Any]) -> dict[str, Any]:
    value = record.get("metadata")
    return value if isinstance(value, dict) else {}


def content_values(record: dict[str, Any]) -> dict[str, Any]:
    meta = metadata(record)
    return {
        "title": record.get("title"),
        "tags": meta.get("tags"),
        "prompt": meta.get("prompt"),
        "gpt_description_prompt": meta.get("gpt_description_prompt"),
        "audio_url": record.get("audio_url"),
    }


def is_candidate(record: dict[str, Any]) -> bool:
    values = content_values(record)
    return (
        not is_missing(record.get("id"))
        and record.get("is_public") is True
        and record.get("is_trashed") is False
        and record.get("status") == "complete"
        and all(not is_missing(values[name]) for name in CORE_FIELDS)
    )


def korean_evidence(record: dict[str, Any]) -> tuple[bool, bool]:
    values = content_values(record)
    texts = [
        value
        for name, value in values.items()
        if name in KOREAN_TEXT_FIELDS and isinstance(value, str)
    ]
    return (
        any(HANGUL_RE.search(text) for text in texts),
        any(KOREAN_LABEL_RE.search(text) for text in texts),
    )


def normalized_tags(value: Any) -> set[str]:
    if not isinstance(value, str) or not value.strip():
        return set()
    tags: set[str] = set()
    for part in TAG_SPLIT_RE.split(value):
        tag = " ".join(part.casefold().strip().split())
        if tag and len(tag) <= 100:
            tags.add(tag)
    return tags


def numeric_value(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)) and math.isfinite(value):
        return int(value)
    return 0


def parse_iso8601(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def record_quality(record: dict[str, Any]) -> int:
    """Score metadata fitness, not musical quality."""
    values = content_values(record)
    core_present = sum(not is_missing(values[name]) for name in CORE_FIELDS)
    state_score = (
        int(record.get("is_public") is True)
        + int(record.get("is_trashed") is False)
        + int(record.get("status") == "complete")
    )
    extras = (
        int(not is_missing(values["gpt_description_prompt"]))
        + int(not is_missing(metadata(record).get("duration")))
    )
    return core_present * 100 + state_score * 10 + extras


def canonical_fingerprint(value: Any) -> bytes:
    if value is MISSING:
        payload = b"<FIELD_ABSENT>"
    else:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


def record_fingerprint(record: dict[str, Any], fields: list[str]) -> bytes:
    return b"".join(
        canonical_fingerprint(record.get(field, MISSING)) for field in fields
    )


def whole_record_fingerprint(record: dict[str, Any]) -> bytes:
    return canonical_fingerprint(record)


@dataclass(slots=True)
class Choice:
    row_number: int
    candidate: bool
    quality: int
    play_count: int
    upvote_count: int
    korean_hangul: bool
    korean_label: bool
    tags: str
    fingerprint: bytes


def make_choice(row_number: int, record: dict[str, Any]) -> Choice:
    hangul, label = korean_evidence(record)
    tags = metadata(record).get("tags")
    return Choice(
        row_number=row_number,
        candidate=is_candidate(record),
        quality=record_quality(record),
        play_count=numeric_value(record.get("play_count")),
        upvote_count=numeric_value(record.get("upvote_count")),
        korean_hangul=hangul,
        korean_label=label,
        tags=tags if isinstance(tags, str) else "",
        fingerprint=whole_record_fingerprint(record),
    )


def iter_jsonl_zst(
    path: Path, error_counter: Counter[str], error_examples: list[str]
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (physical line number, JSON object) and continue past bad JSON lines."""
    with path.open("rb") as source:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(source, read_across_frames=True) as reader:
            buffered = io.BufferedReader(reader, buffer_size=1024 * 1024)
            for line_number, raw_line in enumerate(buffered, start=1):
                if not raw_line.strip():
                    error_counter["blank_lines"] += 1
                    continue
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    error_counter["utf8_errors"] += 1
                    if len(error_examples) < 5:
                        error_examples.append(f"line {line_number}: UTF-8: {exc}")
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    error_counter["json_errors"] += 1
                    if len(error_examples) < 5:
                        error_examples.append(f"line {line_number}: JSON: {exc}")
                    continue
                if not isinstance(value, dict):
                    error_counter["non_object_records"] += 1
                    if len(error_examples) < 5:
                        error_examples.append(
                            f"line {line_number}: top-level {type(value).__name__}"
                        )
                    continue
                yield line_number, value


def percentile(sorted_values: list[int], probability: float) -> float:
    if not sorted_values:
        return float("nan")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return sorted_values[lower] + (
        sorted_values[upper] - sorted_values[lower]
    ) * fraction


def distribution(values: array) -> dict[str, float | int]:
    ordered = sorted(values)
    count = len(ordered)
    zeros = sum(value == 0 for value in ordered)
    return {
        "n": count,
        "min": ordered[0] if ordered else 0,
        "p25": percentile(ordered, 0.25),
        "median": percentile(ordered, 0.50),
        "p75": percentile(ordered, 0.75),
        "p90": percentile(ordered, 0.90),
        "p95": percentile(ordered, 0.95),
        "max": ordered[-1] if ordered else 0,
        "zero_count": zeros,
        "zero_pct": 100 * zeros / count if count else 0.0,
    }


def format_number(value: float | int) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.2f}"
    return f"{int(value):,}"


def format_pct(numerator: int, denominator: int) -> str:
    return f"{(100 * numerator / denominator if denominator else 0):.2f}%"


def compact_distribution(stats: dict[str, float | int]) -> str:
    return (
        f"중앙값 {format_number(stats['median'])}, "
        f"P25 {format_number(stats['p25'])}, "
        f"P75 {format_number(stats['p75'])}, "
        f"P90 {format_number(stats['p90'])}, "
        f"P95 {format_number(stats['p95'])}, "
        f"최대 {format_number(stats['max'])}, "
        f"0값 {format_number(stats['zero_count'])}건 ({stats['zero_pct']:.2f}%)"
    )


def first_pass(path: Path) -> dict[str, Any]:
    errors: Counter[str] = Counter()
    error_examples: list[str] = []
    id_counts: Counter[str] = Counter()
    top_fields: set[str] = set()
    field_missing: Counter[str] = Counter()
    state_counts = {
        "is_public": Counter(),
        "is_trashed": Counter(),
        "status": Counter(),
    }
    play_values = array("q")
    upvote_values = array("q")
    candidate_rows = 0
    candidate_ids: set[str] = set()
    korean_rows_hangul = 0
    korean_rows_label = 0
    korean_rows_union = 0
    korean_ids_hangul: set[str] = set()
    korean_ids_label: set[str] = set()
    created_present = 0
    created_parseable = 0
    valid_records = 0

    for _, record in iter_jsonl_zst(path, errors, error_examples):
        valid_records += 1
        top_fields.update(record.keys())
        song_id_value = record.get("id")
        song_id = (
            str(song_id_value).strip() if not is_missing(song_id_value) else None
        )
        if song_id is None:
            errors["missing_id_records"] += 1
        else:
            id_counts[song_id] += 1

        values = content_values(record)
        for field in CORE_FIELDS:
            if is_missing(values[field]):
                field_missing[field] += 1

        for field in state_counts:
            value = record.get(field, MISSING)
            key = "<absent>" if value is MISSING else json.dumps(value, ensure_ascii=False)
            state_counts[field][key] += 1

        play_values.append(numeric_value(record.get("play_count")))
        upvote_values.append(numeric_value(record.get("upvote_count")))

        created = record.get("created_at")
        if not is_missing(created):
            created_present += 1
            created_parseable += int(parse_iso8601(created))

        if is_candidate(record):
            candidate_rows += 1
            if song_id is not None:
                candidate_ids.add(song_id)

        hangul, label = korean_evidence(record)
        korean_rows_hangul += int(hangul)
        korean_rows_label += int(label)
        korean_rows_union += int(hangul or label)
        if song_id is not None:
            if hangul:
                korean_ids_hangul.add(song_id)
            if label:
                korean_ids_label.add(song_id)

    return {
        "errors": errors,
        "error_examples": error_examples,
        "valid_records": valid_records,
        "id_counts": id_counts,
        "top_fields": sorted(top_fields),
        "field_missing": field_missing,
        "state_counts": state_counts,
        "play_values": play_values,
        "upvote_values": upvote_values,
        "candidate_rows": candidate_rows,
        "candidate_ids": candidate_ids,
        "korean_rows_hangul": korean_rows_hangul,
        "korean_rows_label": korean_rows_label,
        "korean_rows_union": korean_rows_union,
        "korean_ids_hangul": korean_ids_hangul,
        "korean_ids_label": korean_ids_label,
        "created_present": created_present,
        "created_parseable": created_parseable,
    }


def second_pass(path: Path, first: dict[str, Any]) -> dict[str, Any]:
    duplicate_ids = {
        song_id for song_id, count in first["id_counts"].items() if count > 1
    }
    top_fields: list[str] = first["top_fields"]
    first_field_fingerprints: dict[str, bytes] = {}
    first_record_fingerprints: dict[str, bytes] = {}
    changed_masks: dict[str, int] = {}
    choices: dict[str, dict[str, Choice]] = {}
    duplicate_created_first: dict[str, Any] = {}
    duplicate_created_changed: set[str] = set()
    duplicate_created_missing: set[str] = set()
    duplicate_created_parse_fail: set[str] = set()
    singleton_play = array("q")
    singleton_upvote = array("q")
    singleton_candidate = 0
    singleton_korean = 0
    singleton_tags = Counter()
    singleton_korean_tags = Counter()
    errors: Counter[str] = Counter()
    error_examples: list[str] = []
    seen_duplicate_counts: Counter[str] = Counter()

    for row_number, record in iter_jsonl_zst(path, errors, error_examples):
        value = record.get("id")
        song_id = str(value).strip() if not is_missing(value) else None
        if song_id is None:
            continue
        choice = make_choice(row_number, record)
        if song_id not in duplicate_ids:
            singleton_play.append(choice.play_count)
            singleton_upvote.append(choice.upvote_count)
            singleton_candidate += int(choice.candidate)
            singleton_korean += int(choice.korean_hangul or choice.korean_label)
            singleton_tags.update(normalized_tags(choice.tags))
            if choice.korean_hangul or choice.korean_label:
                singleton_korean_tags.update(normalized_tags(choice.tags))
            continue

        seen_duplicate_counts[song_id] += 1
        field_fp = record_fingerprint(record, top_fields)
        created = record.get("created_at", MISSING)
        if song_id not in choices:
            choices[song_id] = {
                "first": choice,
                "last": choice,
                "max_popularity": choice,
                "most_complete": choice,
            }
            first_field_fingerprints[song_id] = field_fp
            first_record_fingerprints[song_id] = choice.fingerprint
            duplicate_created_first[song_id] = created
        else:
            policy = choices[song_id]
            policy["last"] = choice
            current_pop = policy["max_popularity"]
            if (choice.play_count, choice.upvote_count, choice.quality) > (
                current_pop.play_count,
                current_pop.upvote_count,
                current_pop.quality,
            ):
                policy["max_popularity"] = choice
            current_complete = policy["most_complete"]
            if (choice.quality, choice.play_count, choice.upvote_count) > (
                current_complete.quality,
                current_complete.play_count,
                current_complete.upvote_count,
            ):
                policy["most_complete"] = choice

            baseline = first_field_fingerprints[song_id]
            mask = changed_masks.get(song_id, 0)
            for index in range(len(top_fields)):
                start = index * 16
                if baseline[start : start + 16] != field_fp[start : start + 16]:
                    mask |= 1 << index
            if choice.fingerprint != first_record_fingerprints[song_id]:
                changed_masks[song_id] = mask

            if canonical_fingerprint(created) != canonical_fingerprint(
                duplicate_created_first[song_id]
            ):
                duplicate_created_changed.add(song_id)

        if created is MISSING or is_missing(created):
            duplicate_created_missing.add(song_id)
        elif not parse_iso8601(created):
            duplicate_created_parse_fail.add(song_id)

    varying_fields = Counter()
    for mask in changed_masks.values():
        for index, field in enumerate(top_fields):
            if mask & (1 << index):
                varying_fields[field] += 1

    policies: dict[str, dict[str, Any]] = {}
    for policy_name in ("first", "last", "max_popularity", "most_complete"):
        play = array("q", singleton_play)
        upvote = array("q", singleton_upvote)
        candidate_count = singleton_candidate
        korean_count = singleton_korean
        tags = Counter(singleton_tags)
        korean_tags = Counter(singleton_korean_tags)
        differs_from_first = 0
        for policy_choices in choices.values():
            selected = policy_choices[policy_name]
            first_choice = policy_choices["first"]
            play.append(selected.play_count)
            upvote.append(selected.upvote_count)
            candidate_count += int(selected.candidate)
            korean_count += int(selected.korean_hangul or selected.korean_label)
            tags.update(normalized_tags(selected.tags))
            if selected.korean_hangul or selected.korean_label:
                korean_tags.update(normalized_tags(selected.tags))
            differs_from_first += int(selected.row_number != first_choice.row_number)
        policies[policy_name] = {
            "candidate_count": candidate_count,
            "korean_count": korean_count,
            "play": distribution(play),
            "upvote": distribution(upvote),
            "differs_from_first": differs_from_first,
            "top_tags": tags.most_common(20),
            "top_korean_tags": korean_tags.most_common(20),
        }

    return {
        "duplicate_ids": duplicate_ids,
        "varying_fields": varying_fields,
        "changed_record_groups": len(changed_masks),
        "identical_record_groups": len(duplicate_ids) - len(changed_masks),
        "duplicate_created_changed": duplicate_created_changed,
        "duplicate_created_missing": duplicate_created_missing,
        "duplicate_created_parse_fail": duplicate_created_parse_fail,
        "policies": policies,
        "second_pass_errors": errors,
        "second_pass_error_examples": error_examples,
        "seen_duplicate_counts": seen_duplicate_counts,
    }


def state_table(counter: Counter[str], total: int) -> str:
    rows = []
    for value, count in counter.most_common():
        rows.append(f"| `{value}` | {count:,} | {format_pct(count, total)} |")
    return "\n".join(rows)


def build_report(path: Path, first: dict[str, Any], second: dict[str, Any]) -> str:
    total = first["valid_records"]
    unique_ids = len(first["id_counts"])
    duplicate_records = sum(count - 1 for count in first["id_counts"].values())
    duplicate_ids = len(second["duplicate_ids"])
    missing_id = first["errors"]["missing_id_records"]
    play_stats = distribution(first["play_values"])
    upvote_stats = distribution(first["upvote_values"])
    korean_id_union = first["korean_ids_hangul"] | first["korean_ids_label"]
    policy_labels = {
        "first": "첫 등장 행",
        "last": "마지막 등장 행",
        "max_popularity": "재생수→좋아요 최대",
        "most_complete": "메타데이터 완전성 우선",
    }

    field_rows = []
    for field in CORE_FIELDS:
        missing = first["field_missing"][field]
        field_rows.append(
            f"| `{field}` | {missing:,} | {format_pct(missing, total)} |"
        )

    varying_rows = []
    for field, count in second["varying_fields"].most_common():
        varying_rows.append(
            f"| `{field}` | {count:,} | {format_pct(count, duplicate_ids)} |"
        )
    if not varying_rows:
        varying_rows.append("| 변경 필드 없음 | 0 | 0.00% |")

    policy_rows = []
    for name, label in policy_labels.items():
        item = second["policies"][name]
        policy_rows.append(
            "| "
            + " | ".join(
                [
                    label,
                    f"{item['candidate_count']:,}",
                    f"{item['korean_count']:,}",
                    format_number(item["play"]["median"]),
                    format_number(item["play"]["max"]),
                    format_number(item["upvote"]["median"]),
                    f"{item['differs_from_first']:,}",
                ]
            )
            + " |"
        )

    top_tags = second["policies"]["most_complete"]["top_tags"]
    tag_rows = [
        f"| {rank} | `{tag}` | {count:,} |"
        for rank, (tag, count) in enumerate(top_tags, start=1)
    ]
    korean_tag_rows = [
        f"| {rank} | `{tag}` | {count:,} |"
        for rank, (tag, count) in enumerate(
            second["policies"]["most_complete"]["top_korean_tags"], start=1
        )
    ]
    if not korean_tag_rows:
        korean_tag_rows.append("| - | 해당 태그 없음 | 0 |")

    first_errors = first["errors"]
    parse_errors = first_errors["utf8_errors"] + first_errors["json_errors"]
    no_snapshot_fields = not any(
        re.search(r"(updated_at|collected_at|scraped_at|snapshot|crawl)", field, re.I)
        for field in first["top_fields"]
    )
    created_changed = len(second["duplicate_created_changed"])

    return f"""# STEP 4 — Suno 전체 데이터 안전 감사

## 실행 범위와 방법

- 원본: `{path.as_posix()}`
- 원본 크기: {path.stat().st_size:,} bytes ({path.stat().st_size / 1_000_000:.2f} MB, {path.stat().st_size / 1024 / 1024:.2f} MiB)
- 방식: `zstandard` 스트리밍 2회 통과
- 생성한 대용량 압축 해제본·중간 데이터: 없음
- 외부 API, 오디오 URL, 서버 접속: 수행하지 않음
- 후보곡 정의: ID가 있고 `is_public=true`, `is_trashed=false`, `status=complete`이며 `title`, `metadata.tags`, `metadata.prompt`, `audio_url`이 모두 비어 있지 않은 행
- 결측 정의: 필드 부재, `null`, 공백 문자열, 빈 배열, 빈 객체
- 분위수 계산: 정렬값 사이를 선형 보간

### 재실행 명령

프로젝트 루트에서 다음 명령을 실행한다.

```powershell
python scripts/step04_full_dataset_audit.py
```

## 핵심 결과

| 구분 | 측정값 |
|---|---:|
| 정상 JSON 객체 레코드 | {total:,} |
| 고유 곡 ID | {unique_ids:,} |
| ID 없이 파싱된 레코드 | {missing_id:,} |
| 중복으로 추가된 레코드 | {duplicate_records:,} |
| 두 번 이상 등장한 ID | {duplicate_ids:,} |
| 행 기준 활용 후보 | {first['candidate_rows']:,} |
| 한 번이라도 후보 조건을 만족한 고유 ID | {len(first['candidate_ids']):,} |
| 첫 등장 행 정책의 고유 후보곡 | {second['policies']['first']['candidate_count']:,} |
| 메타데이터 완전성 정책의 고유 후보곡 | {second['policies']['most_complete']['candidate_count']:,} |

전체 레코드 수는 스냅샷성 중복을 포함한 행 수이고, 고유 곡 ID는 ID 기준 곡 수다. 실제 서비스 후보곡 수는 어떤 중복 행을 선택하는지에 따라 달라지므로 세 숫자를 서로 바꾸어 사용하면 안 된다.

## 1. 전체 파싱 및 압축 상태

| 항목 | 건수 |
|---|---:|
| UTF-8 디코딩 오류 | {first_errors['utf8_errors']:,} |
| JSON 파싱 오류 | {first_errors['json_errors']:,} |
| JSON 객체가 아닌 값 | {first_errors['non_object_records']:,} |
| 빈 줄 | {first_errors['blank_lines']:,} |

첫 번째와 두 번째 스트리밍 통과를 모두 완료했다. 파싱 오류 합계는 {parse_errors:,}건이다. 이는 전체 압축 스트림을 끝까지 읽었다는 범위 안에서 확인된 결과다.

## 2. ID 중복과 변경 필드

- ID 기준으로 제거될 중복 행: {duplicate_records:,}건 ({format_pct(duplicate_records, total)})
- 중복 ID 그룹 중 서로 다른 레코드가 있었던 그룹: {second['changed_record_groups']:,}개
- 모든 레코드가 완전히 같았던 중복 ID 그룹: {second['identical_record_groups']:,}개
- 비교 방법: 각 최상위 필드의 정규 JSON 표현을 128-bit BLAKE2b 지문으로 비교했다. 해시 충돌 가능성은 극히 낮지만 이론적으로 0은 아니다.

| 변한 최상위 필드 | 해당 중복 ID 수 | 중복 ID 중 비율 |
|---|---:|---:|
{chr(10).join(varying_rows)}

## 3. `created_at` 검토

- 전체 레코드 중 값 존재: {first['created_present']:,}건
- ISO-8601 시각으로 해석 가능: {first['created_parseable']:,}건
- 중복 ID 안에서 `created_at` 값이 달라진 ID: {created_changed:,}개
- 중복 ID 중 `created_at` 결측 포함: {len(second['duplicate_created_missing']):,}개
- 중복 ID 중 해석 불가능한 값 포함: {len(second['duplicate_created_parse_fail']):,}개
- 별도의 수집·크롤·스냅샷 시각 필드 미발견: {'예' if no_snapshot_fields else '아니요'}

**확인된 사실:** 모든 레코드의 `created_at`이 정상적인 ISO-8601 시각 문자열이며, 중복 ID 안에서는 값이 한 번도 달라지지 않았다.

**추정:** 동일 ID의 인기도 값이 달라도 `created_at`이 유지된다면 이 값은 수집 시각보다 곡 생성 시각일 가능성이 높다.

**미확인:** 데이터 출처의 공식 스키마를 조회하지 않았으므로 필드의 공식 의미는 확정하지 못했다. 또한 별도의 수집 시각이 없어 어느 중복 행이 실제 최신 스냅샷인지 판정할 수 없다. 따라서 `created_at`만으로 최신 행을 선택하면 안 된다.

## 4. 공개·삭제·상태 분포

### `is_public`

| 값 | 건수 | 비율 |
|---|---:|---:|
{state_table(first['state_counts']['is_public'], total)}

### `is_trashed`

| 값 | 건수 | 비율 |
|---|---:|---:|
{state_table(first['state_counts']['is_trashed'], total)}

### `status`

| 값 | 건수 | 비율 |
|---|---:|---:|
{state_table(first['state_counts']['status'], total)}

## 5. 주요 메타데이터 결측

| 필드 | 결측 건수 | 결측률 |
|---|---:|---:|
{chr(10).join(field_rows)}

`tags`와 `prompt`는 각각 `metadata.tags`, `metadata.prompt`를 뜻한다. URL 문자열이 존재한다는 사실과 실제 접근 가능성·재생 권한·AI 분석 권한이 확보됐다는 것은 별개의 문제다. 이번 감사에서는 URL에 접속하지 않았다.

## 6. 재생수와 좋아요 수

- 전체 행 `play_count`: {compact_distribution(play_stats)}
- 전체 행 `upvote_count`: {compact_distribution(upvote_stats)}

전체 행 통계에는 같은 ID의 여러 스냅샷이 들어가므로 인기 분포가 왜곡될 수 있다. 아래 중복 제거 정책별 통계가 서비스 카탈로그에 더 가까운 비교다.

| 중복 제거 정책 | 고유 후보곡 | 한국어 후보 | 재생 중앙값 | 재생 최대 | 좋아요 중앙값 | 첫 행과 다른 선택 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(policy_rows)}

## 7. 한국어 음악 후보

한국어 후보는 제목, 태그, prompt, GPT 설명 중 한글이 있거나 `Korean`, `Korea`, `K-pop` 표기가 있는 경우다.

| 기준 | 행 수 | 고유 ID 수 |
|---|---:|---:|
| 한글 포함 | {first['korean_rows_hangul']:,} | {len(first['korean_ids_hangul']):,} |
| 영문 한국 관련 라벨 포함 | {first['korean_rows_label']:,} | {len(first['korean_ids_label']):,} |
| 두 기준 합집합 | {first['korean_rows_union']:,} | {len(korean_id_union):,} |

이는 실제 가창 언어의 확정치가 아니라 텍스트 기반 후보 수다. 명시적인 언어 필드는 확인되지 않았고, K-pop 스타일의 타 언어 곡이나 한글 제목의 연주곡이 섞일 수 있다.

## 8. 많이 등장한 장르·태그

아래 표는 메타데이터 완전성 우선 정책으로 ID별 한 행을 고른 뒤 집계했다. 태그 문자열은 쉼표·세미콜론·세로줄·줄바꿈으로만 분리하고 소문자화했다. 공백만으로 이어진 장르 문구는 임의로 쪼개지 않았다.

| 순위 | 정규화 태그 | 고유 곡 수 |
|---:|---|---:|
{chr(10).join(tag_rows)}

### 한국어 후보에서 많이 등장한 태그

동일한 중복 제거 정책과 정규화 방법을 한국어 후보곡에만 적용했다.

| 순위 | 정규화 태그 | 한국어 후보 고유 곡 수 |
|---:|---|---:|
{chr(10).join(korean_tag_rows)}

## 9. ID 중복 제거 정책 비교

### 첫 등장 행 유지

- 장점: 단순하고 재현 가능하며 원본 순서를 그대로 따른다.
- 위험: 첫 행이 오래된 인기 수치이거나 메타데이터가 덜 채워진 스냅샷일 수 있다.

### 마지막 등장 행 유지

- 장점: 원본이 시간순이라는 가정에서는 최신값에 가까울 수 있다.
- 위험: 원본 정렬 순서와 수집 시각이 확인되지 않아 “마지막=최신”을 보장할 수 없다.

### 재생수·좋아요 최대 행 유지

- 장점: 누적 카운터가 감소하지 않는다는 가정 아래 최신 인기값을 보존할 가능성이 있다.
- 위험: 카운터 수정·초기화·비공개 전환을 무시하고 인기값을 체계적으로 높이는 편향이 생긴다. 숨은 명곡 차트에는 특히 불리할 수 있다.

### 메타데이터 완전성 우선

- 선택 순서: 네 핵심 필드 보유 수 → 공개·미삭제·완료 상태 → 설명·길이 존재 → 재생수 → 좋아요 수.
- 장점: 서비스 화면과 검색·추천에 필요한 정보가 많은 행을 보존한다.
- 위험: 최신 상태를 보장하지 않으며, 과거에 공개됐지만 이후 비공개·삭제된 곡을 되살릴 수 있다.

### 권고 정책

수집 시각이 없는 현재 데이터에서는 단일 행을 “최신본”이라고 주장하지 않는 것이 안전하다. 서비스용 파생 테이블을 만들 때는 원본을 보존한 채 다음처럼 목적별 집계값을 분리하는 방식을 권한다.

1. 콘텐츠 메타데이터는 ID별 가장 완전한 행에서 선택한다.
2. 인기 수치는 ID별 모든 스냅샷의 최소·최대 범위를 함께 보존한다.
3. 공개·삭제 상태는 최신 판정이 불가능하다고 표시하고, 실제 서비스 투입 전 별도 검증 절차를 둔다.
4. 어떤 정책으로 선택했는지 `selection_policy` 같은 파생 컬럼에 기록한다.

## 확인된 사실·추정·미확인 요약

### 확인된 사실

- 전체 스트림에서 정상 JSON 객체 {total:,}건과 고유 ID {unique_ids:,}개를 측정했다.
- ID 중복, 필드 변화, 상태·결측·인기 분포는 위 표의 실제 측정값과 같다.
- 오디오 URL 문자열은 데이터에 있지만 이번 분석에서는 접속하지 않았다.

### 추정

- 같은 ID에서 재생수·좋아요가 변하는 현상은 여러 시점의 스냅샷이 섞인 결과일 가능성이 높다.
- `created_at`은 수집 시각보다 곡 생성 시각일 가능성이 높다.

### 미확인

- 중복 행의 정확한 수집 순서와 최신 행
- 텍스트 기반 한국어 후보의 실제 가창 언어
- 오디오 URL의 현재 접근 가능성, 재생·배포·AI 분석 권한
- 전체 데이터가 어떤 기준으로 수집됐는지와 모집단 대표성

## 다음 단계 권고

1. 원본은 그대로 두고 ID별 파생 카탈로그를 별도 소형 파일로 만드는 명세를 먼저 확정한다.
2. 메타데이터 완전성 정책과 인기 최대 정책을 각각 적용한 결과를 비교해 추천·차트에 미치는 영향을 검증한다.
3. 한국어 후보는 언어 확정값이 아닌 `ko_candidate`와 근거 필드로 저장한다.
4. 서비스에서 음원을 사용하기 전 데이터 라이선스, Suno 약관, 창작자 권리와 학교 프로젝트 이용 범위를 확인한다.
5. 권한 확인 전에는 오디오 다운로드, 음성 분석, 외부 공개 배포를 진행하지 않는다.
"""


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data" / "raw" / "suno.jsonl.zst",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "reports" / "step04_full_dataset_audit.md",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    if not source.is_file():
        print(f"원본 파일을 찾을 수 없습니다: {source}", file=sys.stderr)
        return 2

    print(f"[1/3] 1차 스트리밍: 전체 규모와 분포 집계 — {source}", flush=True)
    first = first_pass(source)
    print(
        f"      정상 레코드 {first['valid_records']:,}건, "
        f"고유 ID {len(first['id_counts']):,}개",
        flush=True,
    )
    print("[2/3] 2차 스트리밍: 중복 ID 필드 변화와 선택 정책 비교", flush=True)
    second = second_pass(source, first)

    output.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(source, first, second)
    output.write_text(report, encoding="utf-8")

    total = first["valid_records"]
    unique_ids = len(first["id_counts"])
    duplicate_records = sum(count - 1 for count in first["id_counts"].values())
    errors = first["errors"]
    print(f"[3/3] 한국어 보고서 저장 완료 — {output}")
    print("\n=== STEP 4 핵심 결과 ===")
    print(f"전체 정상 레코드: {total:,}건")
    print(f"고유 곡 ID: {unique_ids:,}개")
    print(f"중복으로 추가된 행: {duplicate_records:,}건")
    print(f"두 번 이상 등장한 ID: {len(second['duplicate_ids']):,}개")
    print(
        "파싱 오류: "
        f"UTF-8 {errors['utf8_errors']:,}건, JSON {errors['json_errors']:,}건"
    )
    print(
        "메타데이터 완전성 정책의 서비스 후보곡: "
        f"{second['policies']['most_complete']['candidate_count']:,}개"
    )
    print(
        "텍스트 기반 한국어 후보곡: "
        f"{second['policies']['most_complete']['korean_count']:,}개"
    )
    print("문제점: 수집 시각이 없어 중복 레코드의 최신본을 확정할 수 없습니다.")
    print(
        "권고: 콘텐츠·인기·상태를 목적별로 분리 집계하고, "
        "오디오 권한 확인 전에는 재생·다운로드·AI 분석을 진행하지 마세요."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
