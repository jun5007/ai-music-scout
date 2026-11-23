"""Read-only structural audit of source_prompt for STEP 21.

The output contains aggregate counts and redacted structural examples only. It
never stores prompt or lyric text and never modifies the catalog or STEP 9 files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = ROOT / "data" / "processed" / "suno_catalog.sqlite"
DEFAULT_SAMPLE = ROOT / "data" / "processed" / "semantic_pilot" / "sample.jsonl"
DEFAULT_OUTPUT = ROOT / "reports" / "step21_lyrics_audit_summary.json"

SECTION_RE = re.compile(
    r"^\s*\[(verse|chorus|pre[- ]?chorus|bridge|intro|outro|hook|refrain|"
    r"interlude|instrumental|solo)(?:[^\]]*)\]\s*$",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
INSTRUMENTAL_RE = re.compile(
    r"\b(?:instrumental|no vocals?|no lyrics?|without vocals?)\b|기악|연주곡|보컬\s*없|가사\s*없",
    re.IGNORECASE,
)
INSTRUCTION_RE = re.compile(
    r"\b(?:style|genre|bpm|tempo|vocal|voice|make|create|song about|key signature|"
    r"male singer|female singer|male vocal|female vocal)\b|스타일|장르|템포|남성\s*보컬|여성\s*보컬",
    re.IGNORECASE,
)


def readonly_connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def prompt_features(prompt: str) -> dict:
    normalized = prompt.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = [line.strip() for line in normalized.split("\n") if line.strip()]
    marker_names: list[str] = []
    marker_indexes: list[int] = []
    for index, line in enumerate(lines):
        match = SECTION_RE.match(line)
        if match:
            marker_names.append(match.group(1).lower().replace(" ", "-"))
            marker_indexes.append(index)
    first_marker = marker_indexes[0] if marker_indexes else None
    after_marker = lines[first_marker + 1 :] if first_marker is not None else []
    body_lines = [line for line in after_marker if not SECTION_RE.match(line) and not (line.startswith("[") and line.endswith("]"))]
    body_text = " ".join(body_lines)
    body_tokens = WORD_RE.findall(body_text)
    marker_body = bool(marker_names and len(body_lines) >= 2 and len(body_text) >= 40 and len(body_tokens) >= 8)
    unmarked_multiline = bool(not marker_names and len(lines) >= 4 and len(normalized) >= 100 and len(WORD_RE.findall(normalized)) >= 20)
    explicit_instrumental = bool(INSTRUMENTAL_RE.search(normalized))
    instruction_hits = len(INSTRUCTION_RE.findall(normalized))
    tag_like = bool(len(lines) <= 2 and (normalized.count(",") >= 2 or len(normalized) < 80))
    if marker_body:
        category = "marker_with_body"
    elif marker_names:
        category = "marker_without_sufficient_body"
    elif explicit_instrumental:
        category = "explicit_instrumental_without_lyric_body"
    elif unmarked_multiline:
        category = "unmarked_multiline_candidate"
    elif tag_like or instruction_hits:
        category = "instruction_or_tag_like"
    else:
        category = "ambiguous"
    return {
        "category": category,
        "char_count": len(normalized),
        "line_count": len(lines),
        "marker_names": marker_names,
        "marker_count": len(marker_names),
        "body_line_count": len(body_lines),
        "body_token_count": len(body_tokens),
        "literal_verse_or_chorus": "[verse]" in normalized.casefold() or "[chorus]" in normalized.casefold(),
        "explicit_instrumental": explicit_instrumental,
        "instruction_hits": instruction_hits,
        "mixed_marker_and_instruction": marker_body and instruction_hits > 0,
        "instrumental_lyric_conflict": marker_body and explicit_instrumental,
    }


class Aggregate:
    def __init__(self) -> None:
        self.total = 0
        self.nonempty = 0
        self.categories: Counter[str] = Counter()
        self.markers: Counter[str] = Counter()
        self.flags: Counter[str] = Counter()
        self.lengths: list[int] = []
        self.lines: list[int] = []
        self.examples: dict[str, list[dict]] = defaultdict(list)

    def add(self, song_id: str, prompt: str) -> None:
        self.total += 1
        if prompt.strip():
            self.nonempty += 1
        feature = prompt_features(prompt)
        self.categories[feature["category"]] += 1
        self.markers.update(feature["marker_names"])
        for flag in (
            "literal_verse_or_chorus",
            "explicit_instrumental",
            "mixed_marker_and_instruction",
            "instrumental_lyric_conflict",
        ):
            if feature[flag]:
                self.flags[flag] += 1
        self.lengths.append(feature["char_count"])
        self.lines.append(feature["line_count"])
        category = feature["category"]
        example = {
            "record_key": hashlib.sha256(song_id.encode("utf-8")).hexdigest()[:12],
            "char_count": feature["char_count"],
            "line_count": feature["line_count"],
            "markers": feature["marker_names"],
            "body_line_count": feature["body_line_count"],
            "body_token_count": feature["body_token_count"],
            "instruction_hits": feature["instruction_hits"],
            "explicit_instrumental": feature["explicit_instrumental"],
        }
        candidates = self.examples[category]
        candidates.append(example)
        candidates.sort(key=lambda item: item["record_key"])
        del candidates[5:]

    def summary(self) -> dict:
        return {
            "total": self.total,
            "nonempty": self.nonempty,
            "categories": dict(sorted(self.categories.items())),
            "section_markers": dict(self.markers.most_common()),
            "flags": dict(sorted(self.flags.items())),
            "char_count": {
                "min": min(self.lengths, default=0),
                "p25": percentile(self.lengths, 0.25),
                "median": int(statistics.median(self.lengths)) if self.lengths else 0,
                "p75": percentile(self.lengths, 0.75),
                "p95": percentile(self.lengths, 0.95),
                "max": max(self.lengths, default=0),
            },
            "line_count": {
                "median": int(statistics.median(self.lines)) if self.lines else 0,
                "p75": percentile(self.lines, 0.75),
                "p95": percentile(self.lines, 0.95),
                "max": max(self.lines, default=0),
            },
            "redacted_examples": dict(self.examples),
        }


def load_sample_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            ids.add(str(json.loads(line)["song_id"]))
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    sample_ids = load_sample_ids(args.sample)
    catalog = Aggregate()
    sample = Aggregate()
    started = time.perf_counter()
    with readonly_connection(args.catalog) as connection:
        schema = [row[1] for row in connection.execute("PRAGMA table_info(songs)")]
        if "source_prompt" not in schema:
            raise RuntimeError("songs.source_prompt is missing")
        for song_id, prompt in connection.execute("SELECT song_id, source_prompt FROM songs"):
            text = prompt or ""
            catalog.add(song_id, text)
            if song_id in sample_ids:
                sample.add(song_id, text)
    result = {
        "schema_version": 1,
        "classifier_status": "heuristic_candidates_not_verified_lyrics",
        "prompt_text_persisted": False,
        "catalog_path": str(args.catalog.relative_to(ROOT)),
        "sample_path": str(args.sample.relative_to(ROOT)),
        "sample_expected": len(sample_ids),
        "catalog": catalog.summary(),
        "step09_sample": sample.summary(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # ASCII escaping keeps the summary printable in the default Windows CP949 terminal.
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
