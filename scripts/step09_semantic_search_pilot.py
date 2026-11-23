"""Run the STEP 9 metadata-only semantic-search pilot.

The script is intentionally independent from the STEP 8 web application. It:
1. reads the catalog through a read-only SQLite URI;
2. creates a deterministic, stratified sample of at most 5,000 songs;
3. embeds only title and tags with multilingual-e5-small;
4. compares semantic retrieval with a literal keyword baseline; and
5. writes portable artifacts and a Korean report.

Paths can be overridden with environment variables or CLI options. Existing
sample and embedding artifacts are reused, so moving the pilot directory to a
different machine does not require sampling or embedding the catalog again.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import platform
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import psutil


MODEL_ID_DEFAULT = "intfloat/multilingual-e5-small"
MODEL_LICENSE = "MIT"
MODEL_CARD_URL = "https://huggingface.co/intfloat/multilingual-e5-small"
DEFAULT_SEED = 20261116
DEFAULT_SAMPLE_SIZE = 5_000
DEFAULT_BATCH_SIZE = 32
EMBEDDING_DIMENSION = 384
SAMPLE_SCHEMA_VERSION = 1

TEST_QUERIES: list[dict[str, Any]] = [
    {"query": "비 오는 날 듣기 좋은 잔잔한 피아노 음악", "evidence": ["piano", "calm", "soft", "rain", "ambient", "잔잔", "피아노"]},
    {"query": "신나는 여성 보컬 댄스 음악", "evidence": ["female", "vocal", "dance", "pop", "upbeat", "여성", "댄스"]},
    {"query": "운동할 때 듣기 좋은 강렬한 록", "evidence": ["rock", "hard rock", "energetic", "power", "guitar", "록"]},
    {"query": "밤에 혼자 듣는 몽환적인 음악", "evidence": ["dreamy", "ethereal", "ambient", "night", "atmospheric", "몽환"]},
    {"query": "집중할 때 듣기 좋은 가사 없는 음악", "evidence": ["instrumental", "ambient", "minimal", "piano", "focus", "가사 없는"]},
    {"query": "신나는 힙합과 랩 음악", "evidence": ["hip hop", "hip-hop", "hiphop", "rap", "trap", "랩"]},
    {"query": "따뜻한 카페에서 듣는 어쿠스틱 음악", "evidence": ["acoustic", "folk", "cafe", "warm", "guitar", "어쿠스틱"]},
    {"query": "영화 예고편 같은 웅장한 오케스트라 음악", "evidence": ["orchestral", "cinematic", "epic", "symphonic", "trailer", "오케스트라"]},
    {"query": "밤 드라이브에 어울리는 레트로 신스웨이브", "evidence": ["synthwave", "retro", "synth", "80s", "drive", "신스웨이브"]},
    {"query": "늦은 저녁에 듣는 부드러운 재즈와 색소폰", "evidence": ["jazz", "saxophone", "smooth", "lounge", "재즈", "색소폰"]},
    {"query": "명상할 때 듣는 자연스럽고 평온한 앰비언트", "evidence": ["meditation", "ambient", "nature", "peaceful", "calm", "명상"]},
    {"query": "이별 후 듣는 슬픈 발라드", "evidence": ["ballad", "sad", "melancholic", "heartbreak", "emotional", "발라드"]},
    {"query": "여름 해변 분위기의 밝은 트로피컬 팝", "evidence": ["tropical", "summer", "beach", "pop", "bright", "여름"]},
    {"query": "거친 기타와 드럼이 강한 헤비메탈", "evidence": ["heavy metal", "metal", "guitar", "drums", "aggressive", "헤비메탈"]},
    {"query": "한국 전통 악기와 현대 음악이 섞인 퓨전", "evidence": ["korean", "traditional", "gugak", "gayageum", "fusion", "국악", "가야금", "전통"]},
]

CANONICAL_GENRES = (
    "pop", "rock", "hip hop", "rap", "electronic", "edm", "dance",
    "jazz", "blues", "classical", "orchestral", "metal", "folk",
    "country", "r&b", "soul", "reggae", "ambient", "cinematic",
    "synthwave", "punk", "indie", "acoustic", "ballad", "latin",
    "funk", "gospel", "trap", "house", "techno", "lofi",
)

TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣]+")
KEYWORD_STOPWORDS = {
    "음악", "노래", "듣기", "듣는", "좋은", "좋기", "할", "때", "같은",
    "어울리는", "분위기", "강한", "섞인", "현대", "에서", "후", "과", "와",
}


@dataclass(frozen=True)
class Song:
    song_id: str
    title: str
    creator_id: str
    creator_name: str
    creator_handle: str
    tags: str
    play_count_min: int
    play_count_max: int
    upvote_count_min: int
    upvote_count_max: int
    ko_candidate: int
    popularity_band: str
    genre_bucket: str

    @property
    def document(self) -> str:
        # Deliberately excludes description, source_prompt, audio_url and lyrics.
        return f"passage: Title: {self.title}. Tags: {self.tags}."


def project_root() -> Path:
    override = os.getenv("AMS_PROJECT_ROOT")
    return Path(override).expanduser().resolve() if override else Path(__file__).resolve().parents[1]


def default_path(env_name: str, relative: str) -> Path:
    override = os.getenv(env_name)
    return Path(override).expanduser().resolve() if override else project_root() / relative


def readonly_connection(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"Catalog not found: {path}")
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only=ON")
    return conn


def stable_score(song_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{song_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def genre_bucket(tags: str) -> str:
    normalized = " " + re.sub(r"[^a-z0-9&]+", " ", tags.lower()) + " "
    for genre in CANONICAL_GENRES:
        if f" {genre} " in normalized:
            return genre
    return "other"


def quota_parts(total: int, parts: int = 4) -> list[int]:
    base, extra = divmod(total, parts)
    return [base + (1 if index < extra else 0) for index in range(parts)]


def band_for(value: int, quantiles: Sequence[int]) -> str:
    if value <= quantiles[0]:
        return "Q1"
    if value <= quantiles[1]:
        return "Q2"
    if value <= quantiles[2]:
        return "Q3"
    return "Q4"


def catalog_quantiles(conn: sqlite3.Connection, eligible_count: int) -> list[int]:
    values: list[int] = []
    for fraction in (0.25, 0.50, 0.75):
        offset = min(eligible_count - 1, max(0, int(eligible_count * fraction)))
        row = conn.execute(
            "SELECT play_count_max FROM songs WHERE state_conflict=0 "
            "ORDER BY play_count_max, song_id LIMIT 1 OFFSET ?",
            (offset,),
        ).fetchone()
        values.append(int(row[0]))
    return values


def select_round_robin(
    candidates: list[tuple[int, Song]], target: int, creator_counts: Counter[str]
) -> list[Song]:
    ordered_candidates = sorted(candidates, key=lambda item: (item[0], item[1].song_id))
    selected: list[Song] = []
    selected_ids: set[str] = set()

    for creator_cap in (2, 4, math.inf):
        groups: dict[str, list[tuple[int, Song]]] = defaultdict(list)
        for score, song in ordered_candidates:
            if song.song_id not in selected_ids:
                groups[song.genre_bucket].append((score, song))
        ordered_genres = sorted(groups, key=lambda name: (name == "other", name))
        progress = True
        while len(selected) < target and progress:
            progress = False
            for genre in ordered_genres:
                pool = groups[genre]
                while pool:
                    _, song = pool.pop(0)
                    if song.song_id in selected_ids:
                        continue
                    creator_key = song.creator_id or song.creator_handle or song.song_id
                    if creator_counts[creator_key] >= creator_cap:
                        continue
                    selected.append(song)
                    selected_ids.add(song.song_id)
                    creator_counts[creator_key] += 1
                    progress = True
                    break
                if len(selected) >= target:
                    break
    return selected


def create_sample(catalog: Path, sample_size: int, seed: int) -> tuple[list[Song], dict[str, Any]]:
    started = time.perf_counter()
    with readonly_connection(catalog) as conn:
        eligible = int(conn.execute("SELECT COUNT(*) FROM songs WHERE state_conflict=0").fetchone()[0])
        ko_eligible = int(conn.execute(
            "SELECT COUNT(*) FROM songs WHERE state_conflict=0 AND ko_candidate=1"
        ).fetchone()[0])
        wanted = min(sample_size, eligible)
        ko_target = min(ko_eligible, round(wanted * 0.20))
        non_ko_target = wanted - ko_target
        quantiles = catalog_quantiles(conn, eligible)

        targets: dict[tuple[int, str], int] = {}
        for ko_value, total in ((1, ko_target), (0, non_ko_target)):
            for index, count in enumerate(quota_parts(total), start=1):
                targets[(ko_value, f"Q{index}")] = count

        heaps: dict[tuple[int, str], list[tuple[int, str, Song]]] = defaultdict(list)
        cursor = conn.execute(
            "SELECT song_id,title,creator_id,creator_name,creator_handle,tags,"
            "play_count_min,play_count_max,upvote_count_min,upvote_count_max,ko_candidate "
            "FROM songs WHERE state_conflict=0 ORDER BY song_id"
        )
        scanned = 0
        for row in cursor:
            scanned += 1
            band = band_for(int(row[7]), quantiles)
            key = (int(row[10]), band)
            capacity = max(targets[key] * 8, targets[key])
            song = Song(
                song_id=str(row[0]), title=str(row[1] or ""), creator_id=str(row[2] or ""),
                creator_name=str(row[3] or ""), creator_handle=str(row[4] or ""),
                tags=str(row[5] or ""), play_count_min=int(row[6] or 0),
                play_count_max=int(row[7] or 0), upvote_count_min=int(row[8] or 0),
                upvote_count_max=int(row[9] or 0), ko_candidate=int(row[10] or 0),
                popularity_band=band, genre_bucket=genre_bucket(str(row[5] or "")),
            )
            score = stable_score(song.song_id, seed)
            item = (-score, song.song_id, song)
            heap = heaps[key]
            if len(heap) < capacity:
                heapq.heappush(heap, item)
            elif score < -heap[0][0]:
                heapq.heapreplace(heap, item)

    creator_counts: Counter[str] = Counter()
    selected: list[Song] = []
    for key in sorted(targets, key=lambda item: (-item[0], item[1])):
        candidates = [(-neg_score, song) for neg_score, _, song in heaps[key]]
        chosen = select_round_robin(candidates, targets[key], creator_counts)
        if len(chosen) != targets[key]:
            raise RuntimeError(f"Could not fill stratum {key}: {len(chosen)}/{targets[key]}")
        selected.extend(chosen)
    selected.sort(key=lambda song: song.song_id)

    if len({song.song_id for song in selected}) != len(selected):
        raise RuntimeError("Duplicate song IDs in sample")
    metadata = {
        "sample_schema_version": SAMPLE_SCHEMA_VERSION,
        "seed": seed,
        "requested_sample_size": sample_size,
        "sample_size": len(selected),
        "catalog_eligible_count": eligible,
        "catalog_ko_eligible_count": ko_eligible,
        "play_count_quantiles": quantiles,
        "ko_count": sum(song.ko_candidate for song in selected),
        "unique_creator_count": len({song.creator_id or song.creator_handle for song in selected}),
        "genre_bucket_count": len({song.genre_bucket for song in selected}),
        "genre_distribution": dict(Counter(song.genre_bucket for song in selected).most_common()),
        "stratum_distribution": dict(Counter(
            f"ko={song.ko_candidate}/{song.popularity_band}" for song in selected
        )),
        "selection_seconds": round(time.perf_counter() - started, 3),
        "selection_policy": "SHA-256 fixed-seed candidates; 20% Korean candidates; play-count quartiles; genre round-robin; creator cap with deterministic fallback",
        "scanned_rows": scanned,
    }
    return selected, metadata


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_sample(path: Path, songs: Sequence[Song]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for song in songs:
            handle.write(json.dumps(asdict(song), ensure_ascii=False, separators=(",", ":")) + "\n")


def load_sample(path: Path) -> list[Song]:
    with path.open("r", encoding="utf-8") as handle:
        return [Song(**json.loads(line)) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def observed_rss_mib() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def load_model(model_id: str, device: str, allow_download: bool):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id, device=device, local_files_only=not allow_download)


def encode_documents(
    model: Any, songs: Sequence[Song], batch_size: int
) -> tuple[np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    peak_rss = observed_rss_mib()
    arrays: list[np.ndarray] = []
    chunk_size = max(batch_size * 8, batch_size)
    for start in range(0, len(songs), chunk_size):
        texts = [song.document for song in songs[start : start + chunk_size]]
        encoded = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)
        arrays.append(encoded)
        peak_rss = max(peak_rss, observed_rss_mib())
        print(f"embedded {min(start + chunk_size, len(songs)):,}/{len(songs):,}", flush=True)
    matrix = np.concatenate(arrays, axis=0)
    elapsed = time.perf_counter() - started
    return matrix, {
        "embedding_seconds": round(elapsed, 3),
        "documents_per_second": round(len(songs) / elapsed, 3),
        "observed_peak_rss_mib": round(peak_rss, 2),
        "embedding_shape": list(matrix.shape),
        "embedding_dtype": str(matrix.dtype),
        "batch_size": batch_size,
    }


def keyword_tokens(query: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(query) if token not in KEYWORD_STOPWORDS and len(token) > 1]


def result_payload(song: Song, score: float | None, evidence: Sequence[str]) -> dict[str, Any]:
    haystack = f"{song.title} {song.tags}".lower()
    visible = [term for term in evidence if term.lower() in haystack]
    return {
        "song_id": song.song_id,
        "title": song.title,
        "creator_name": song.creator_name or song.creator_handle,
        "tags": song.tags,
        "play_count_min": song.play_count_min,
        "play_count_max": song.play_count_max,
        "ko_candidate": song.ko_candidate,
        "score": None if score is None else round(float(score), 6),
        "visible_evidence": visible,
    }


def semantic_search(
    model: Any, matrix: np.ndarray, songs: Sequence[Song], query: str,
    evidence: Sequence[str], top_k: int = 5,
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    query_vector = model.encode(
        [f"query: {query}"], convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32, copy=False)[0]
    scores = matrix @ query_vector
    top_indices = np.argpartition(scores, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    elapsed_ms = (time.perf_counter() - started) * 1000
    return [result_payload(songs[index], scores[index], evidence) for index in top_indices], elapsed_ms


def keyword_search(
    songs: Sequence[Song], query: str, evidence: Sequence[str], top_k: int = 5
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    tokens = keyword_tokens(query)
    ranked: list[tuple[int, int, int, Song]] = []
    for song in songs:
        title = song.title.lower()
        tags = song.tags.lower()
        title_hits = sum(token in title for token in tokens)
        tag_hits = sum(token in tags for token in tokens)
        score = title_hits * 3 + tag_hits
        if score:
            ranked.append((score, title_hits, tag_hits, song))
    ranked.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3].song_id))
    elapsed_ms = (time.perf_counter() - started) * 1000
    return [result_payload(song, float(score), evidence) for score, _, _, song in ranked[:top_k]], elapsed_ms


def run_comparison(model: Any, matrix: np.ndarray, songs: Sequence[Song]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    semantic_times: list[float] = []
    keyword_times: list[float] = []
    for item in TEST_QUERIES:
        semantic, semantic_ms = semantic_search(model, matrix, songs, item["query"], item["evidence"])
        keyword, keyword_ms = keyword_search(songs, item["query"], item["evidence"])
        semantic_times.append(semantic_ms)
        keyword_times.append(keyword_ms)
        comparisons.append({
            "query": item["query"],
            "evidence_terms": item["evidence"],
            "semantic": semantic,
            "keyword": keyword,
            "semantic_visible_evidence_count": sum(bool(row["visible_evidence"]) for row in semantic),
            "keyword_visible_evidence_count": sum(bool(row["visible_evidence"]) for row in keyword),
            "semantic_search_ms": round(semantic_ms, 3),
            "keyword_search_ms": round(keyword_ms, 3),
        })
        print(f"compared: {item['query']}", flush=True)
    timing = {
        "semantic_search_ms_median": round(float(np.median(semantic_times)), 3),
        "semantic_search_ms_min": round(min(semantic_times), 3),
        "semantic_search_ms_max": round(max(semantic_times), 3),
        "keyword_search_ms_median": round(float(np.median(keyword_times)), 3),
        "keyword_search_ms_min": round(min(keyword_times), 3),
        "keyword_search_ms_max": round(max(keyword_times), 3),
    }
    return comparisons, timing


def md_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def short_tags(tags: str, length: int = 90) -> str:
    compact = " ".join(tags.split())
    return compact if len(compact) <= length else compact[: length - 1] + "…"


def result_table(rows: Sequence[dict[str, Any]], semantic: bool) -> list[str]:
    if not rows:
        return ["검색 결과 없음"]
    score_name = "코사인 유사도" if semantic else "키워드 점수"
    lines = [f"| 순위 | 제목 | 태그 | {score_name} | 제목·태그상 근거 |", "|---:|---|---|---:|---|"]
    for index, row in enumerate(rows, start=1):
        evidence = ", ".join(row["visible_evidence"]) or "명시적 근거 없음"
        lines.append(
            f"| {index} | {md_escape(row['title'])} | {md_escape(short_tags(row['tags']))} | "
            f"{row['score']:.6f} | {md_escape(evidence)} |"
        )
    return lines


def build_report(metadata: dict[str, Any], comparisons: Sequence[dict[str, Any]]) -> str:
    sample = metadata["sample"]
    embedding = metadata["embedding"]
    timing = metadata["search_timing"]
    ordered = sorted(comparisons, key=lambda row: row["semantic_visible_evidence_count"], reverse=True)
    good = ordered[:3]
    weak = ordered[-3:]
    lines = [
        "# STEP 9 — AI 의미 검색 소규모 실험 보고서", "",
        "## 핵심 결과", "",
        f"상태 충돌이 없는 서비스 후보곡 중 **{sample['sample_size']:,}곡**을 고정 시드로 선정해 텍스트 임베딩 기반 의미 검색을 실험했다. 기존 STEP 8 웹사이트는 변경하지 않았다.", "",
        f"- 모델: `intfloat/multilingual-e5-small` ({MODEL_LICENSE})",
        f"- 임베딩: {embedding['embedding_shape'][0]:,} × {embedding['embedding_shape'][1]} `float32`, L2 정규화",
        f"- 입력 메타데이터: 제목과 태그만 사용",
        f"- 제외 데이터: `source_prompt`, 설명, 오디오 URL, 음원 파일",
        f"- 장치: `{metadata['environment']['device']}`",
        f"- 임베딩 생성 시간: {embedding['embedding_seconds']:.3f}초 ({embedding['documents_per_second']:.3f}곡/초)",
        f"- 관찰된 최대 프로세스 RSS: {embedding['observed_peak_rss_mib']:.2f} MiB",
        f"- 의미 검색 15회 중앙값: {timing['semantic_search_ms_median']:.3f} ms",
        f"- 기존 표본·임베딩 재사용: {'예' if embedding.get('reused') else '아니오(최초 생성)'}",
        "", "## 확인된 사실과 평가 범위", "",
        "이 보고서는 제목과 태그에 나타난 텍스트만으로 결과를 해석한다. 실제 음원을 듣지 않았으며 음질, 가창, 편곡 완성도를 평가하지 않았다. `제목·태그상 근거`는 미리 공개한 개념어가 결과 텍스트에 보이는지 표시한 관찰값이지 정확도 점수가 아니다. 사람의 적합성 라벨이 없으므로 정밀도·재현율 같은 정확도 지표를 제시하지 않는다.",
        "", "## 모델과 라이선스", "",
        f"- 공식 모델 카드: {MODEL_CARD_URL}",
        f"- 라이선스: {MODEL_LICENSE}",
        f"- 실제 캐시 revision: `{metadata['model']['revision']}`",
        f"- 임베딩 차원: {metadata['model']['embedding_dimension']}",
        "- 공식 사용법에 따라 질의에는 `query: `, 곡 문서에는 `passage: ` 접두어를 사용했다.",
        "- 모델은 로컬에서 실행했으며 외부 AI API로 곡 메타데이터를 전송하지 않았다.",
        "", "## 데이터 선정 방법", "",
        f"- 전체 카탈로그: 414,737곡",
        f"- 상태 충돌 제외 후 대상: {sample['catalog_eligible_count']:,}곡",
        f"- 대상 중 한국어 후보: {sample['catalog_ko_eligible_count']:,}곡",
        f"- 실험 표본: {sample['sample_size']:,}곡 (한국어 후보 {sample['ko_count']:,}곡)",
        f"- 고유 창작자: {sample['unique_creator_count']:,}명",
        f"- 재생수 Q1/Q2/Q3 경계: {', '.join(format(x, ',') for x in sample['play_count_quantiles'])}",
        f"- 고정 시드: `{sample['seed']}`",
        f"- 정책: {sample['selection_policy']}",
        "", "표본은 한국어 후보 20%와 비후보 80%로 나눈 뒤 각 그룹을 재생수 사분위 구간에 균등 배분했다. 각 구간에서는 고정 시드 SHA-256 우선순위, 장르 버킷 순환 선택, 창작자당 우선 2곡 제한을 적용했다. 부족할 때만 제한을 단계적으로 완화했다.",
        "", "## 검색 문서와 임베딩 생성", "",
        "곡 문서는 `passage: Title: {title}. Tags: {tags}.` 형식이다. 가사나 생성 지시가 섞일 수 있는 `source_prompt`와 결측률이 높은 설명은 사용하지 않았다. 문서는 배치 단위로 CPU에서 처리하고 384차원 벡터를 `float32` NumPy 파일로 저장했다. 코사인 유사도는 정규화 벡터의 내적으로 계산했다.",
        "", "## 실행 환경과 성능", "",
        "| 항목 | 측정값 |", "|---|---:|",
        f"| 운영체제 | {md_escape(metadata['environment']['platform'])} |",
        f"| Python | {metadata['environment']['python']} |",
        f"| CPU 논리 코어 | {metadata['environment']['logical_cpu_count']} |",
        f"| RAM | {metadata['environment']['ram_gib']:.2f} GiB |",
        f"| PyTorch | {metadata['environment']['torch']} |",
        f"| Sentence Transformers | {metadata['environment']['sentence_transformers']} |",
        f"| CUDA 사용 가능 | {metadata['environment']['cuda_available']} |",
        f"| 표본 선정 | {sample['selection_seconds']:.3f}초 |",
        f"| 임베딩 생성 | {embedding['embedding_seconds']:.3f}초 |",
        f"| 의미 검색 중앙값 | {timing['semantic_search_ms_median']:.3f} ms |",
        f"| 키워드 검색 중앙값 | {timing['keyword_search_ms_median']:.3f} ms |",
        f"| 관찰 최대 RSS | {embedding['observed_peak_rss_mib']:.2f} MiB |",
        "", "검색 시간은 모델이 이미 메모리에 올라온 상태에서 질의 임베딩 생성과 5,000개 벡터 내적을 합친 값이다. 다른 장비의 속도를 보장하지 않는다.",
        "", "## 기존 키워드 검색과 실제 비교", "",
        "키워드 기준선은 동일한 5,000곡의 제목·태그에서 한국어 질의 토큰이 문자 그대로 포함되는지를 본다. 번역이나 동의어 확장은 하지 않았다.", "",
    ]
    for number, item in enumerate(comparisons, start=1):
        lines.extend([
            f"### Q{number}. {item['query']}", "",
            f"- 의미 검색: {item['semantic_search_ms']:.3f} ms, 상위 5개 중 사전 정의 개념어가 제목·태그에 보이는 결과 {item['semantic_visible_evidence_count']}개",
            f"- 키워드 검색: {item['keyword_search_ms']:.3f} ms, 결과 {len(item['keyword'])}개",
            "", "의미 검색", "",
            *result_table(item["semantic"], semantic=True), "", "키워드 검색", "",
            *result_table(item["keyword"], semantic=False), "",
        ])
    lines.extend([
        "## 잘 검색된 경우와 실패 사례", "",
        "다음 구분은 사람의 정답 판정이 아니라, 상위 결과의 제목·태그에서 사전 정의 개념어가 얼마나 직접 관찰되는지에 따른 정성적 점검이다.", "",
        "### 상대적으로 근거가 많이 보인 질의", "",
        *[f"- `{row['query']}`: 상위 5개 중 {row['semantic_visible_evidence_count']}개에서 명시적 텍스트 근거 관찰" for row in good],
        "", "### 근거가 약하거나 실패 가능성이 큰 질의", "",
        *[f"- `{row['query']}`: 상위 5개 중 {row['semantic_visible_evidence_count']}개에서만 명시적 텍스트 근거 관찰" for row in weak],
        "", "명시적 근거가 없는 결과가 반드시 틀렸다는 뜻은 아니지만, 현재 메타데이터만으로는 적합성을 검증할 수 없다. 반대로 개념어가 보이더라도 실제 음악이 질의 분위기에 맞는지는 미확인이다.",
        "", "## 영어 태그와 한국어 질의 연결", "",
        "키워드 기준선은 한국어 단어가 영어 태그와 문자 그대로 일치하지 않아 결과가 적거나 없을 수 있다. 의미 검색이 영어 장르·분위기 태그가 있는 곡을 한국어 질의로 반환한 사례는 다국어 연결 가능성을 보여주지만, 이는 소규모 표본의 관찰이며 사람 평가 기반 정확도는 아니다.",
        "", "## 산출물과 재실행", "",
        "- `sample.jsonl`: 표본 메타데이터 5,000행",
        "- `embeddings.npy`: 정규화된 문서 임베딩",
        "- `comparison_results.json`: 15개 질의의 두 검색 결과",
        "- `run_metadata.json`: 환경·시간·메모리·해시",
        f"- 이번 실행의 표본·임베딩 재사용 여부: {'재사용함' if embedding.get('reused') else '새로 생성함'}",
        "", "Windows와 Ubuntu 모두 프로젝트 루트에서 다음처럼 실행한다.", "",
        "```bash",
        "python scripts/step09_semantic_search_pilot.py",
        "```",
        "", "경로는 `AMS_PROJECT_ROOT`, `AMS_CATALOG_PATH`, `AMS_SEMANTIC_OUTPUT_DIR` 환경변수 또는 CLI 옵션으로 바꿀 수 있다. 기존 `sample.jsonl`과 `embeddings.npy`의 설정·해시가 맞으면 이를 재사용하므로 전체 카탈로그를 다시 읽거나 5,000곡을 다시 임베딩하지 않는다.",
        "", "## 전체 카탈로그 확장 판단", "",
        "414,737곡을 float32 384차원으로 저장하면 순수 벡터만 약 607.5 MiB가 필요하다. 실제 생성 시간과 최대 메모리는 이번 5,000곡 CPU 실험을 단순 비례한 추정으로 확정하지 않는다. 전체 처리는 학교 GPU 서버에서 배치 처리, 체크포인트 재시작, 모델 revision 고정, 벡터 인덱스 선택과 사람 평가셋 구축 후 진행하는 것이 적절하다.",
        "", "## STEP 10 웹사이트 통합 판단", "",
        "**조건부 통합 가능**이다. 현재 산출물로 5,000곡 실험 검색 API를 만들 수 있지만, 바로 기본 검색을 대체하면 안 된다. 먼저 사람이 평가한 질의-곡 적합성 표본을 만들고, 키워드 검색을 유지한 채 의미 검색을 선택 기능으로 추가하며, 모델 로딩 시간과 동시 요청 처리를 검증해야 한다. 전체 카탈로그 통합은 GPU 서버에서 벡터 생성 후 별도의 ANN 인덱스를 구축하는 단계로 분리한다.",
        "", "## 한계와 미확인", "",
        "- 음악을 듣지 않았으므로 실제 분위기·악기·가창 적합성은 미확인이다.",
        "- 태그가 부정확하거나 빈약하면 의미 검색도 잘못될 수 있다.",
        "- 한국어 후보는 기존 휴리스틱이며 실제 가창 언어 판정이 아니다.",
        "- Suno 페이지 접근성과 음원 사용 권한은 확인하지 않았다.",
        "- 사람 평가가 없으므로 검색 정확도 수치를 주장할 수 없다.",
    ])
    return "\n".join(lines) + "\n"


def environment_info(device: str) -> dict[str, Any]:
    import importlib.metadata
    import torch

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpu_count": psutil.cpu_count(),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "ram_gib": round(psutil.virtual_memory().total / (1024**3), 2),
        "torch": importlib.metadata.version("torch"),
        "transformers": importlib.metadata.version("transformers"),
        "sentence_transformers": importlib.metadata.version("sentence-transformers"),
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=default_path("AMS_CATALOG_PATH", "data/processed/suno_catalog.sqlite"))
    parser.add_argument("--output-dir", type=Path, default=default_path("AMS_SEMANTIC_OUTPUT_DIR", "data/processed/semantic_pilot"))
    parser.add_argument("--report", type=Path, default=project_root() / "reports/step09_semantic_search_pilot.md")
    parser.add_argument("--model", default=os.getenv("AMS_EMBEDDING_MODEL", MODEL_ID_DEFAULT))
    parser.add_argument("--device", default=os.getenv("AMS_DEVICE", "cpu"))
    parser.add_argument("--sample-size", type=int, default=int(os.getenv("AMS_SAMPLE_SIZE", DEFAULT_SAMPLE_SIZE)))
    parser.add_argument("--seed", type=int, default=int(os.getenv("AMS_RANDOM_SEED", DEFAULT_SEED)))
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("AMS_EMBED_BATCH_SIZE", DEFAULT_BATCH_SIZE)))
    parser.add_argument("--allow-model-download", action="store_true", help="Allow the named Hugging Face model to download if absent")
    parser.add_argument("--force", action="store_true", help="Rebuild sample and embeddings")
    parser.add_argument("--query", help="Run one ad-hoc query after preparing/reusing artifacts")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.sample_size < 1 or args.sample_size > 5_000:
        raise SystemExit("--sample-size must be between 1 and 5000 for STEP 9")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    sample_path = args.output_dir / "sample.jsonl"
    embedding_path = args.output_dir / "embeddings.npy"
    metadata_path = args.output_dir / "run_metadata.json"
    comparison_path = args.output_dir / "comparison_results.json"

    old_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    reusable_sample = (
        not args.force and sample_path.exists()
        and old_metadata.get("sample", {}).get("seed") == args.seed
        and old_metadata.get("sample", {}).get("sample_size") == args.sample_size
    )
    if reusable_sample:
        songs = load_sample(sample_path)
        sample_metadata = old_metadata["sample"]
        print(f"reused sample: {len(songs):,}", flush=True)
    else:
        songs, sample_metadata = create_sample(args.catalog, args.sample_size, args.seed)
        save_sample(sample_path, songs)
        print(f"created sample: {len(songs):,}", flush=True)

    sample_sha = sha256_file(sample_path)
    model_started = time.perf_counter()
    model = load_model(args.model, args.device, args.allow_model_download)
    model_load_seconds = time.perf_counter() - model_started
    dimension = int(model.get_embedding_dimension())
    if dimension != EMBEDDING_DIMENSION:
        raise RuntimeError(f"Unexpected embedding dimension: {dimension}")

    reusable_embeddings = (
        not args.force and embedding_path.exists()
        and old_metadata.get("sample_sha256") == sample_sha
        and old_metadata.get("model", {}).get("model_id") == args.model
        and old_metadata.get("embedding", {}).get("embedding_shape") == [len(songs), dimension]
    )
    if reusable_embeddings:
        matrix = np.load(embedding_path, mmap_mode="r")
        embedding_metadata = old_metadata["embedding"] | {"reused": True}
        print(f"reused embeddings: {matrix.shape}", flush=True)
    else:
        matrix, embedding_metadata = encode_documents(model, songs, args.batch_size)
        np.save(embedding_path, matrix, allow_pickle=False)
        embedding_metadata["reused"] = False

    revision = "unresolved"
    try:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(args.model, local_files_only=True))
        revision = snapshot.name
    except Exception:
        pass

    comparisons, search_timing = run_comparison(model, matrix, songs)
    write_json(comparison_path, comparisons)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_relative_artifacts": {
            "sample": "data/processed/semantic_pilot/sample.jsonl",
            "embeddings": "data/processed/semantic_pilot/embeddings.npy",
            "comparison": "data/processed/semantic_pilot/comparison_results.json",
        },
        "catalog_open_mode": "mode=ro&immutable=1; PRAGMA query_only=ON",
        "sample_sha256": sample_sha,
        "embedding_sha256": sha256_file(embedding_path),
        "sample": sample_metadata,
        "model": {
            "model_id": args.model,
            "revision": revision,
            "license": MODEL_LICENSE,
            "model_card": MODEL_CARD_URL,
            "embedding_dimension": dimension,
            "model_load_seconds": round(model_load_seconds, 3),
            "query_prefix": "query: ",
            "document_prefix": "passage: ",
        },
        "embedding": embedding_metadata,
        "search_timing": search_timing,
        "environment": environment_info(args.device),
        "safety": {
            "source_prompt_used": False,
            "description_used": False,
            "audio_url_used": False,
            "audio_accessed": False,
            "external_ai_api_used": False,
        },
    }
    write_json(metadata_path, metadata)
    args.report.write_text(build_report(metadata, comparisons), encoding="utf-8", newline="\n")

    if args.query:
        results, elapsed_ms = semantic_search(model, matrix, songs, args.query, [])
        print(json.dumps({"query": args.query, "elapsed_ms": elapsed_ms, "results": results}, ensure_ascii=False, indent=2))

    print("\nSTEP 9 complete")
    print(f"sample={len(songs):,}")
    print(f"embeddings={embedding_path}")
    print(f"report={args.report}")
    print(f"embedding_seconds={embedding_metadata['embedding_seconds']}")
    print(f"semantic_search_median_ms={search_timing['semantic_search_ms_median']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
