"""Lazy, local-only semantic search over the STEP 9 pilot embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEMANTIC_DIR = PROJECT_ROOT / "data" / "processed" / "semantic_pilot"
SEMANTIC_DIR = Path(
    os.environ.get("AI_MUSIC_SCOUT_SEMANTIC_DIR", DEFAULT_SEMANTIC_DIR)
).expanduser().resolve()
MODEL_ID = os.environ.get(
    "AI_MUSIC_SCOUT_EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)
DEVICE = os.environ.get("AI_MUSIC_SCOUT_EMBEDDING_DEVICE", "cpu")
MAX_QUERY_LENGTH = 200
MAX_PAGE = 500
EXPECTED_SAMPLE_SIZE = 5_000
EXPECTED_DIMENSION = 384
QUERY_CACHE_SIZE = 32


class SemanticUnavailableError(RuntimeError):
    """Raised when the optional semantic-search feature cannot be initialized."""


class SemanticQueryError(ValueError):
    """Raised for a user query that is not safe or useful to process."""


@dataclass(frozen=True)
class SemanticHit:
    song_id: str
    similarity: float
    rank: int


@dataclass(frozen=True)
class SemanticPage:
    hits: list[SemanticHit]
    query: str
    page: int
    page_size: int
    has_previous: bool
    has_next: bool
    initialization_ms: float
    search_ms: float
    total_ms: float
    from_cache: bool


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rss_mib() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


class SemanticSearchService:
    """Load one pinned local model and reuse a memory-mapped embedding matrix."""

    def __init__(
        self,
        semantic_dir: Path = SEMANTIC_DIR,
        *,
        model_id: str = MODEL_ID,
        device: str = DEVICE,
        model_loader: Callable[[str, str, str], Any] | None = None,
    ) -> None:
        self.semantic_dir = Path(semantic_dir).expanduser().resolve()
        self.model_id = model_id
        self.device = device
        self._model_loader = model_loader or self._default_model_loader
        self._lock = threading.RLock()
        self._model: Any | None = None
        self._matrix: np.ndarray | None = None
        self._song_ids: list[str] = []
        self._metadata: dict[str, Any] = {}
        self._state = "not_loaded"
        self._error_message: str | None = None
        self._initialization_ms = 0.0
        self._rss_before_mib = 0.0
        self._rss_after_mib = 0.0
        self._query_cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    @property
    def sample_path(self) -> Path:
        return self.semantic_dir / "sample.jsonl"

    @property
    def embedding_path(self) -> Path:
        return self.semantic_dir / "embeddings.npy"

    @property
    def metadata_path(self) -> Path:
        return self.semantic_dir / "run_metadata.json"

    @staticmethod
    def _default_model_loader(model_id: str, revision: str, device: str) -> Any:
        # local_files_only=True is the hard guard against an implicit model download.
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        snapshot_path = Path(
            snapshot_download(model_id, revision=revision, local_files_only=True)
        )
        if snapshot_path.name != revision:
            raise SemanticUnavailableError("고정된 모델 revision을 로컬 캐시에서 찾지 못했습니다.")
        return SentenceTransformer(
            str(snapshot_path), device=device, local_files_only=True
        )

    @staticmethod
    def normalize_query(query: str) -> str:
        normalized = " ".join(str(query).strip().split())
        if not normalized:
            raise SemanticQueryError("AI 의미 검색어를 입력해 주세요.")
        if len(normalized) > MAX_QUERY_LENGTH:
            raise SemanticQueryError(
                f"검색어는 {MAX_QUERY_LENGTH}자 이내로 입력해 주세요."
            )
        if any(ord(character) < 32 for character in normalized):
            raise SemanticQueryError("제어 문자가 포함된 검색어는 사용할 수 없습니다.")
        return normalized

    def _read_and_validate_artifacts(
        self,
    ) -> tuple[dict[str, Any], list[str], np.ndarray]:
        required = (self.sample_path, self.embedding_path, self.metadata_path)
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise SemanticUnavailableError(
                "STEP 9 의미 검색 파일이 없습니다: " + ", ".join(missing)
            )

        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model", {}).get("model_id") != self.model_id:
            raise SemanticUnavailableError("임베딩 모델 ID가 서버 설정과 일치하지 않습니다.")
        metadata_dimension = int(
            metadata.get("model", {}).get("embedding_dimension", 0)
        )
        if metadata_dimension < 1:
            raise SemanticUnavailableError("임베딩 차원 메타데이터가 올바르지 않습니다.")

        if _sha256_file(self.sample_path) != metadata.get("sample_sha256"):
            raise SemanticUnavailableError("표본 파일 SHA-256 검증에 실패했습니다.")
        if _sha256_file(self.embedding_path) != metadata.get("embedding_sha256"):
            raise SemanticUnavailableError("임베딩 파일 SHA-256 검증에 실패했습니다.")

        song_ids: list[str] = []
        with self.sample_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    song_ids.append(str(row["song_id"]))
        expected_count = int(metadata.get("sample", {}).get("sample_size", 0))
        if expected_count != EXPECTED_SAMPLE_SIZE or len(song_ids) != expected_count:
            raise SemanticUnavailableError("STEP 9 표본 행 수가 5,000곡과 일치하지 않습니다.")
        if len(set(song_ids)) != len(song_ids):
            raise SemanticUnavailableError("STEP 9 표본에 중복 곡 ID가 있습니다.")

        matrix = np.load(self.embedding_path, mmap_mode="r", allow_pickle=False)
        if matrix.shape != (len(song_ids), metadata_dimension):
            raise SemanticUnavailableError("표본 순서와 임베딩 행렬 크기가 일치하지 않습니다.")
        if matrix.dtype != np.float32 or not np.isfinite(matrix).all():
            raise SemanticUnavailableError("임베딩 dtype 또는 유한값 검증에 실패했습니다.")
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, atol=2e-6):
            raise SemanticUnavailableError("임베딩 정규화 검증에 실패했습니다.")
        return metadata, song_ids, matrix

    def artifact_status(self) -> dict[str, Any]:
        """Check lightweight artifact presence without importing or loading the model."""
        try:
            required = (self.sample_path, self.embedding_path, self.metadata_path)
            missing = [path.name for path in required if not path.is_file()]
            if missing:
                return {
                    "available": False,
                    "state": self._state,
                    "message": "STEP 9 파일 누락: " + ", ".join(missing),
                    "sample_size": 0,
                    "model_loaded": False,
                }
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            return {
                "available": True,
                "state": self._state,
                "message": self._error_message,
                "sample_size": int(metadata.get("sample", {}).get("sample_size", 0)),
                "model_id": metadata.get("model", {}).get("model_id"),
                "revision": metadata.get("model", {}).get("revision"),
                "embedding_dimension": metadata.get("model", {}).get(
                    "embedding_dimension"
                ),
                "model_loaded": self._state == "ready",
                "initialization_ms": round(self._initialization_ms, 3),
                "rss_before_mib": round(self._rss_before_mib, 2),
                "rss_after_mib": round(self._rss_after_mib, 2),
            }
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return {
                "available": False,
                "state": self._state,
                "message": f"의미 검색 메타데이터를 읽을 수 없습니다: {type(exc).__name__}",
                "sample_size": 0,
                "model_loaded": False,
            }

    def initialize(self) -> float:
        """Initialize exactly once; return time spent by this call in milliseconds."""
        if self._state == "ready":
            return 0.0
        with self._lock:
            if self._state == "ready":
                return 0.0
            if self._state == "failed":
                raise SemanticUnavailableError(
                    self._error_message or "AI 의미 검색을 초기화할 수 없습니다."
                )
            started = time.perf_counter()
            self._state = "loading"
            self._rss_before_mib = _rss_mib()
            try:
                metadata, song_ids, matrix = self._read_and_validate_artifacts()
                revision = str(metadata["model"]["revision"])
                model = self._model_loader(self.model_id, revision, self.device)
                dimension_method = getattr(
                    model, "get_embedding_dimension", None
                ) or getattr(model, "get_sentence_embedding_dimension", None)
                if dimension_method is None or int(dimension_method()) != matrix.shape[1]:
                    raise SemanticUnavailableError(
                        "모델과 저장 임베딩의 차원이 일치하지 않습니다."
                    )
                self._metadata = metadata
                self._song_ids = song_ids
                self._matrix = matrix
                self._model = model
                self._state = "ready"
                self._error_message = None
                self._initialization_ms = (time.perf_counter() - started) * 1_000
                self._rss_after_mib = _rss_mib()
                return self._initialization_ms
            except Exception as exc:
                self._state = "failed"
                self._initialization_ms = (time.perf_counter() - started) * 1_000
                if isinstance(exc, SemanticUnavailableError):
                    self._error_message = str(exc)
                else:
                    self._error_message = (
                        "로컬 AI 모델을 초기화하지 못했습니다. 일반 검색은 계속 사용할 수 있습니다."
                    )
                raise SemanticUnavailableError(self._error_message) from exc

    def _rank(self, query: str) -> tuple[np.ndarray, np.ndarray, bool]:
        with self._lock:
            cached = self._query_cache.get(query)
            if cached is not None:
                self._query_cache.move_to_end(query)
                return cached[0], cached[1], True

        if self._model is None or self._matrix is None:
            raise SemanticUnavailableError("AI 의미 검색 모델이 준비되지 않았습니다.")
        query_vector = self._model.encode(
            [f"query: {query}"],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)[0]
        expected_dimension = int(self._matrix.shape[1])
        if query_vector.shape != (expected_dimension,) or not np.isfinite(
            query_vector
        ).all():
            raise SemanticUnavailableError("질의 임베딩 생성 결과가 올바르지 않습니다.")
        scores = np.asarray(self._matrix @ query_vector, dtype=np.float32)
        order = np.argsort(-scores, kind="stable")
        with self._lock:
            self._query_cache[query] = (order, scores)
            self._query_cache.move_to_end(query)
            while len(self._query_cache) > QUERY_CACHE_SIZE:
                self._query_cache.popitem(last=False)
        return order, scores, False

    def search(
        self, query: str, *, page: int = 1, page_size: int = 24
    ) -> SemanticPage:
        total_started = time.perf_counter()
        normalized = self.normalize_query(query)
        page = max(1, min(int(page), MAX_PAGE))
        page_size = max(1, min(int(page_size), 48))
        initialization_ms = self.initialize()

        search_started = time.perf_counter()
        order, scores, from_cache = self._rank(normalized)
        offset = (page - 1) * page_size
        selected = order[offset : offset + page_size + 1]
        has_next = len(selected) > page_size
        hits = [
            SemanticHit(
                song_id=self._song_ids[int(index)],
                similarity=float(scores[int(index)]),
                rank=offset + rank,
            )
            for rank, index in enumerate(selected[:page_size], start=1)
        ]
        search_ms = (time.perf_counter() - search_started) * 1_000
        total_ms = (time.perf_counter() - total_started) * 1_000
        return SemanticPage(
            hits=hits,
            query=normalized,
            page=page,
            page_size=page_size,
            has_previous=page > 1,
            has_next=has_next,
            initialization_ms=initialization_ms,
            search_ms=search_ms,
            total_ms=total_ms,
            from_cache=from_cache,
        )


semantic_service = SemanticSearchService()

