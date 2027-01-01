"""Grounded, local-only LLM recommendations over the STEP 9 pilot sample."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.database import songs_by_ids
from app.semantic_search import SemanticQueryError, SemanticUnavailableError, semantic_service


MODEL_ID = "Qwen/Qwen3-4B-GGUF"
MODEL_REVISION = "bc640142c66e1fdd12af0bd68f40445458f3869b"
DEFAULT_BASE_URL = "http://127.0.0.1:8081"
DEFAULT_TIMEOUT_SECONDS = 180.0
DEFAULT_HEALTH_TIMEOUT_SECONDS = 0.75
MAX_PREFERENCE_LENGTH = 600
DEFAULT_RESULT_COUNT = 8
MAX_RESULT_COUNT = 10
RETRIEVAL_COUNT = 48
WORD_RE = re.compile(r"[0-9A-Za-z가-힣]+", re.UNICODE)
SPECIAL_MODEL_TOKEN_RE = re.compile(
    r"</?(?:think|s|assistant|user|system)(?:\s[^>]*)?>", re.IGNORECASE
)
LOGGER = logging.getLogger(__name__)


class RecommendationError(RuntimeError):
    """Safe, user-facing recommendation failure."""


class RecommendationInputError(RecommendationError):
    """A safe client input error that should return HTTP 400."""


class LLMRequestError(RecommendationError):
    """Transport failure with a non-sensitive HTTP status for fallback logic."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMStructuredOutputError(RecommendationError):
    """The server responded, but repeated structured output parsing failed."""


class ReasonValidationError(RecommendationError):
    """A reason is structured text, but it fails a deterministic safety check."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class TasteProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preferred_genres: list[str] = Field(default_factory=list, max_length=12)
    preferred_moods: list[str] = Field(default_factory=list, max_length=12)
    preferred_instruments: list[str] = Field(default_factory=list, max_length=12)
    preferred_vocals: list[str] = Field(default_factory=list, max_length=12)
    listening_contexts: list[str] = Field(default_factory=list, max_length=12)
    excluded_genres: list[str] = Field(default_factory=list, max_length=12)
    excluded_moods: list[str] = Field(default_factory=list, max_length=12)
    excluded_vocals: list[str] = Field(default_factory=list, max_length=12)
    excluded_lyrics: list[str] = Field(default_factory=list, max_length=12)
    optional_conditions: list[str] = Field(default_factory=list, max_length=12)
    disliked_elements: list[str] = Field(default_factory=list, max_length=12)
    unknown_information: list[str] = Field(default_factory=list, max_length=12)

    @field_validator("*", mode="before")
    @classmethod
    def clean_string_lists(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("모든 취향 필드는 문자열 배열이어야 합니다.")
        result: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("취향 배열에는 문자열만 사용할 수 있습니다.")
            clean = " ".join(item.strip().split())[:80]
            if clean and clean.casefold() not in {entry.casefold() for entry in result}:
                result.append(clean)
        return result

    def positives(self) -> list[str]:
        return [
            *self.preferred_genres,
            *self.preferred_moods,
            *self.preferred_instruments,
            *self.preferred_vocals,
            *self.listening_contexts,
        ]

    def exclusions(self) -> list[str]:
        return [
            *self.excluded_genres,
            *self.excluded_moods,
            *self.excluded_vocals,
            *self.excluded_lyrics,
        ]


class Explanation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    song_id: str
    reason: str = Field(min_length=8, max_length=260)
    evidence_terms: list[str] = Field(default_factory=list, max_length=8)
    evidence_details: list[dict[str, str | None]] = Field(default_factory=list, max_length=8)
    source: Literal["qwen", "metadata_fallback"] = "qwen"
    grounding_status: Literal["preference_match", "metadata_only", "metadata_missing"] = "preference_match"
    fallback_reason: str | None = None
    fallback_detail: str | None = None


class ExplanationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explanations: list[Explanation]


class ReasonDraft(BaseModel):
    """LLM-authored text only; evidence is never delegated to the model."""

    model_config = ConfigDict(extra="forbid")
    song_id: str
    reason: str = Field(min_length=8, max_length=260)


class ReasonDraftBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    explanations: list[ReasonDraft]


class JsonLLM(Protocol):
    def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any], float]: ...


class LocalLlamaServerClient:
    """Small OpenAI-compatible client restricted to a configured local endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        *,
        model_id: str | None = None,
        health_timeout: float | None = None,
    ) -> None:
        configured = base_url or os.environ.get("AI_MUSIC_SCOUT_LLM_BASE_URL") or DEFAULT_BASE_URL
        self.server_url, self.api_base_url = self._normalize_base_url(configured)
        self.base_url = self.server_url  # Backward-compatible status field.
        self.timeout = timeout if timeout is not None else self._env_seconds(
            "AI_MUSIC_SCOUT_LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, 1.0, 900.0
        )
        self.health_timeout = health_timeout if health_timeout is not None else self._env_seconds(
            "AI_MUSIC_SCOUT_LLM_HEALTH_TIMEOUT_SECONDS", DEFAULT_HEALTH_TIMEOUT_SECONDS, 0.2, 30.0
        )
        self.model_id = (model_id or os.environ.get("AI_MUSIC_SCOUT_LLM_MODEL_ID") or MODEL_ID).strip()
        self.last_response_diagnostics: dict[str, Any] = {}
        if not self.model_id or len(self.model_id) > 240 or any(ord(char) < 32 for char in self.model_id):
            raise RecommendationError("LLM 모델 식별자 설정을 확인할 수 없습니다.")

    @staticmethod
    def _env_seconds(name: str, default: float, minimum: float, maximum: float) -> float:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            return default
        try:
            value = float(raw)
        except ValueError:
            LOGGER.warning("Invalid numeric LLM setting ignored: %s", name)
            return default
        if not minimum <= value <= maximum:
            LOGGER.warning("Out-of-range LLM setting ignored: %s", name)
            return default
        return value

    @staticmethod
    def _normalize_base_url(value: str) -> tuple[str, str]:
        clean = str(value).strip().rstrip("/")
        parsed = urlsplit(clean)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
            raise RecommendationError("LLM 주소 형식을 확인할 수 없습니다.")
        is_local = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        if not is_local and os.environ.get("AI_MUSIC_SCOUT_ALLOW_CUSTOM_LLM_ENDPOINT") != "1":
            raise RecommendationError("LLM 주소는 기본적으로 로컬 127.0.0.1만 허용됩니다.")
        path = parsed.path.rstrip("/")
        if path not in {"", "/v1"}:
            raise RecommendationError("LLM 주소에는 서버 루트 또는 /v1까지만 지정해 주세요.")
        authority = parsed.netloc
        server_url = urlunsplit((parsed.scheme, authority, "", "", "")).rstrip("/")
        return server_url, server_url + "/v1"

    def _endpoint(self, path: str) -> str:
        if path == "/health":
            return self.server_url + path
        return self.api_base_url + "/" + path.lstrip("/")

    def _request(
        self, path: str, payload: dict[str, Any] | None = None, *, timeout: float | None = None
    ) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self._endpoint(path),
            data=data,
            method="GET" if data is None else "POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            LOGGER.warning("LLM request failed: path=%s status=%s", path, exc.code)
            raise LLMRequestError(
                "로컬 생성형 LLM이 요청을 처리하지 못했습니다. 일반 검색과 AI 의미 검색은 계속 사용할 수 있습니다.",
                status_code=exc.code,
            ) from exc
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            LOGGER.warning("LLM request failed: path=%s type=%s", path, type(exc).__name__)
            raise LLMRequestError(
                "로컬 생성형 LLM이 실행 중이지 않거나 응답하지 않습니다. 일반 검색과 AI 의미 검색은 계속 사용할 수 있습니다."
            ) from exc

    def status(self) -> dict[str, Any]:
        try:
            try:
                self._request("/health", timeout=self.health_timeout)
                probe = "health"
            except LLMRequestError as health_error:
                if health_error.status_code not in {404, 405}:
                    raise
                self._request("/models", timeout=self.health_timeout)
                probe = "models"
            return {
                "available": True,
                "model_id": self.model_id,
                "revision": MODEL_REVISION,
                "endpoint": self.server_url,
                "probe": probe,
            }
        except RecommendationError as exc:
            return {
                "available": False,
                "model_id": self.model_id,
                "revision": MODEL_REVISION,
                "endpoint": self.server_url,
                "message": str(exc),
            }

    def complete_json(
        self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        base_payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": "/no_think\n" + system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.1,
            "max_tokens": max_tokens,
            # Qwen's soft switch remains in the system message. This template flag is
            # an additional llama.cpp-supported control and does not replace /no_think.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        formats: list[tuple[dict[str, Any], bool]] = [
            ({
                "type": "json_schema",
                "json_schema": {"name": "grounded_response", "strict": True, "schema": schema},
            }, True),
            ({"type": "json_object"}, True),
            # Compatibility-only final attempt for an older llama.cpp build that
            # rejects chat_template_kwargs. /no_think remains in the system message.
            ({"type": "json_object"}, False),
        ]
        last_error: Exception | None = None
        for attempt, (response_format, use_template_control) in enumerate(formats):
            if attempt == 2 and not (
                isinstance(last_error, LLMRequestError)
                and last_error.status_code in {400, 422}
            ):
                break
            payload = {**base_payload, "response_format": response_format}
            if not use_template_control:
                payload.pop("chat_template_kwargs", None)
            self.last_response_diagnostics = {
                "response_format": response_format["type"],
                "finish_reason": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "structured_output_valid": False,
                "error_code": None,
            }
            try:
                response = self._request("/chat/completions", payload)
                choice = response["choices"][0]
                finish_reason = choice.get("finish_reason")
                usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
                self.last_response_diagnostics = {
                    "response_format": response_format["type"],
                    "finish_reason": finish_reason,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                    "structured_output_valid": False,
                    "error_code": None,
                }
                if finish_reason != "stop":
                    self.last_response_diagnostics["error_code"] = "abnormal_finish_reason"
                    raise LLMStructuredOutputError(
                        "생성형 LLM 응답이 정상 종료되지 않았습니다."
                    )
                content = choice["message"]["content"]
                if not isinstance(content, str):
                    raise TypeError("message content is not text")
                if SPECIAL_MODEL_TOKEN_RE.search(content):
                    self.last_response_diagnostics["error_code"] = "special_token_contamination"
                    raise LLMStructuredOutputError(
                        "생성형 LLM 응답에 비정상 특수 토큰이 포함되었습니다."
                    )
                parsed = json.loads(content)
                if not isinstance(parsed, dict):
                    raise TypeError("structured response is not an object")
                self.last_response_diagnostics["structured_output_valid"] = True
                LOGGER.info(
                    "LLM completion accepted: format=%s finish=%s prompt_tokens=%s completion_tokens=%s",
                    response_format["type"], finish_reason, usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                )
                return parsed, (time.perf_counter() - started) * 1_000
            except LLMRequestError as exc:
                last_error = exc
                self.last_response_diagnostics = {
                    "response_format": response_format["type"],
                    "finish_reason": None,
                    "structured_output_valid": False,
                    "error_code": "http_error",
                    "http_status": exc.status_code,
                }
                if attempt < 2 and exc.status_code in {400, 422}:
                    LOGGER.info(
                        "LLM structured option unsupported; retrying with compatibility level %s",
                        attempt + 2,
                    )
                    continue
                raise
            except LLMStructuredOutputError as exc:
                last_error = exc
                LOGGER.info(
                    "LLM structured completion rejected: format=%s code=%s finish=%s",
                    response_format["type"], self.last_response_diagnostics.get("error_code"),
                    self.last_response_diagnostics.get("finish_reason"),
                )
                if attempt == 0:
                    LOGGER.info("LLM completion incomplete or contaminated; retrying once with json_object")
                    continue
                break
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                last_error = exc
                self.last_response_diagnostics.update({
                    "structured_output_valid": False,
                    "error_code": "invalid_response_shape_or_json",
                })
                if attempt == 0:
                    LOGGER.info("LLM structured output invalid; retrying once with json_object")
                    continue
                break
        raise LLMStructuredOutputError("생성형 LLM의 구조화 응답을 검증할 수 없습니다.") from last_error


@dataclass(frozen=True)
class RankedSong:
    song: dict[str, Any]
    semantic_similarity: float
    preference_boost: float
    dislike_penalty: float
    diversity_penalty: float
    final_score: float
    matched_preferences: list[str]
    matched_dislikes: list[str]


@dataclass(frozen=True)
class EvidencePlan:
    song_id: str
    evidence_terms: list[str]
    evidence_items: list["EvidenceItem"]
    matched_preferences: list[str]
    grounding_status: Literal["preference_match", "metadata_only", "metadata_missing"]


@dataclass(frozen=True)
class EvidenceItem:
    term: str
    source_type: Literal["title", "tag"]
    matched_preference: str | None
    match_basis: Literal["exact_tag", "verified_mapping", "metadata_only"]


GENERIC_PREFERENCE_TERMS = {
    "music", "song", "음악", "노래", "추천", "듣기", "좋은", "원해", "원하는",
}
PROHIBITED_LISTENING_CLAIMS = re.compile(r"(들어보|청취|음질|가창력|보컬 실력)")
SUSPICIOUS_REASON_FRAGMENT = re.compile(r"[{}\[\]]|(?:['\"]\s*[,}]\s*[\{\[])")
KOREAN_SENTENCE_ENDING = re.compile(r"(?:다|요)[.!?]?$", re.UNICODE)
REASON_RELATION_WORDS = ("요청", "취향", "분위기", "상황", "장르", "악기", "보컬", "태그", "제목", "느낌", "요소", "선호")
CONTEXT_WORDS = {
    "날", "밤", "아침", "새벽", "저녁", "낮", "비", "눈", "날씨", "계절",
    "산책", "운동", "공부", "집중", "퇴근", "출근", "드라이브", "여행", "파티",
    "카페", "집", "혼자", "친구", "잠", "휴식", "명상", "작업", "독서",
}
CONTEXT_ENDINGS = ("하면서", "할 때", "할때", "듣는 때", "동안", "에서", "하기 전", "한 후")
INTERNAL_REASON_TERMS = re.compile(
    r"program_evidence_terms|program_evidence|verified_evidence|matched_preference_terms|"
    r"명시적\s*태그\s*매핑|프로젝트의\s*매핑",
    re.IGNORECASE,
)
UNNATURAL_REASON_RE = re.compile(r"태그은|제목가|(?:및|또는)(?=[가-힣A-Za-z])")

# Conservative lexical links between user wording and creator-supplied tags.
# These are metadata translations, not claims derived from listening to audio.
VERIFIED_TAG_MAPPINGS: dict[str, tuple[str, ...]] = {
    "잔잔한": ("soft", "calm", "gentle", "mellow", "peaceful", "quiet"),
    "잔잔하게": ("soft", "calm", "gentle", "mellow", "peaceful", "quiet"),
    "조용한": ("quiet", "calm", "soft", "peaceful"),
    "차분한": ("calm", "soft", "mellow", "peaceful"),
    "신나는": ("energetic", "upbeat", "lively", "exciting"),
    "빠른": ("fast", "uptempo", "up-tempo", "high bpm"),
    "강한": ("aggressive", "powerful", "heavy"),
    "밝은": ("bright", "cheerful", "uplifting"),
    "느린": ("slow", "downtempo", "down-tempo"),
    "몽환적인": ("ethereal", "dreamy", "dreamlike"),
    "몽환적": ("ethereal", "dreamy", "dreamlike"),
    "감성적인": ("emotional", "sentimental"),
    "감성적": ("emotional", "sentimental"),
    "슬픈": ("sad", "melancholic"),
    "우울한": ("melancholic", "sad"),
    "피아노": ("piano",),
    "발라드": ("ballad",),
    "어쿠스틱": ("acoustic",),
    "재즈": ("jazz",),
    "록": ("rock",),
    "락": ("rock",),
    "힙합": ("hip hop", "hip-hop", "hiphop"),
    "여성 보컬": ("female vocal", "female vocals", "female singer", "female voice"),
    "남성 보컬": ("male vocal", "male vocals", "male singer", "male voice"),
    "보컬": ("vocal", "vocals", "singer", "singing", "voice", "female singer", "male singer"),
    "사람 목소리": ("vocal", "vocals", "singer", "singing", "voice", "female singer", "male singer"),
    "노랫소리": ("vocal", "vocals", "singer", "singing", "voice"),
    "랩": ("rap", "rapper", "rapping"),
    "가사": ("lyrics", "lyrical"),
    "랩 가사": ("rap lyrics",),
    "욕설": ("explicit", "profanity", "profane"),
}

AMBIGUOUS_MOOD_MODIFIERS = {"soft", "gentle", "mellow", "quiet"}
INSTRUMENT_TAG_WORDS = {
    "piano", "guitar", "drum", "drums", "trumpet", "violin", "sax", "saxophone",
    "bass", "strings", "flute", "cello", "synth", "synthesizer",
}
MOOD_CONTEXT_WORDS = {"mood", "atmosphere", "ambient", "ambience", "emotional", "sentimental"}


def _normalize_grounding_text(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).strip().split()).casefold()


def _clean_metadata_term(value: Any, *, max_length: int = 120) -> str:
    clean = " ".join(unicodedata.normalize("NFKC", str(value or "")).strip().split())
    if not clean or any(ord(character) < 32 for character in clean):
        return ""
    return clean[:max_length]


def _is_grounded_in_input(value: str, original: str) -> bool:
    value_normalized = _normalize_grounding_text(value)
    original_normalized = _normalize_grounding_text(original)
    if not value_normalized:
        return False
    if value_normalized in original_normalized:
        return True
    value_tokens = [token for token in WORD_RE.findall(value_normalized) if len(token) >= 2]
    return bool(value_tokens) and all(token in original_normalized for token in value_tokens)


def _looks_like_listening_context(value: str) -> bool:
    normalized = _normalize_grounding_text(value)
    tokens = set(WORD_RE.findall(normalized))
    return bool(tokens & CONTEXT_WORDS) or any(ending in normalized for ending in CONTEXT_ENDINGS)


def _dedupe_strings(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        clean = " ".join(str(value).strip().split())[:80]
        normalized = _normalize_grounding_text(clean)
        if clean and normalized not in seen:
            result.append(clean)
            seen.add(normalized)
    return result


PROFILE_LEXICONS: dict[str, dict[str, tuple[str, ...]]] = {
    "preferred_genres": {
        "재즈": ("재즈",), "록": ("록", "락"), "팝": ("팝",), "힙합": ("힙합",),
        "EDM": ("edm",), "댄스": ("댄스",), "발라드": ("발라드",),
        "클래식": ("클래식",), "포크": ("포크",), "어쿠스틱": ("어쿠스틱",),
    },
    "preferred_moods": {
        "잔잔한": ("잔잔한",), "조용한": ("조용한",), "차분한": ("차분한",),
        "몽환적인": ("몽환적인", "몽환적"), "신나는": ("신나는",),
        "빠른": ("빠른",), "밝은": ("밝은",), "느린": ("느린",),
        "우울한": ("우울한",), "감성적인": ("감성적인", "감성적"),
    },
    "preferred_instruments": {
        "피아노": ("피아노",), "드럼": ("드럼",), "기타": ("기타",),
        "바이올린": ("바이올린",), "트럼펫": ("트럼펫",), "색소폰": ("색소폰",),
    },
    "preferred_vocals": {
        "여성 보컬": ("여성 보컬", "여자 보컬", "여성 목소리"),
        "남성 보컬": ("남성 보컬", "남자 보컬", "남성 목소리"),
        "사람 목소리": ("사람 목소리", "가수 목소리", "노랫소리"),
        "허밍": ("허밍",), "랩 보컬": ("랩 목소리", "랩 보컬"),
        "보컬": ("보컬",),
    },
    "listening_contexts": {
        "공부할 때": ("공부할 때", "공부하면서", "시험 공부"),
        "운동할 때": ("운동할 때", "운동하면서"),
        "산책할 때": ("산책할 때", "산책하면서"),
        "새벽 드라이브": ("새벽 드라이브",),
        "드라이브": ("드라이브",),
    },
    "excluded_lyrics": {
        "랩 가사": ("랩 가사",), "욕설": ("욕설",), "가사": ("가사", "노랫말"),
    },
}

NEGATIVE_SCOPE_RE = re.compile(
    r"싫|제외|빼\s*줘|빼고|피하|없어야|없는|없었으면|들어가지\s*않|나오지\s*않|안\s*돼|금지"
)
OPTIONAL_SCOPE_RE = re.compile(
    r"(?:있|없)어도\s*(?:괜찮|되)|괜찮아|상관없"
)
POSITIVE_SCOPE_RE = re.compile(
    r"좋아|좋은|원해|원하|듣고\s*싶|추천해|선호"
)


def _mention_polarities(original: str, aliases: tuple[str, ...]) -> set[str]:
    text = _normalize_grounding_text(original)
    polarities: set[str] = set()
    for alias in sorted(aliases, key=len, reverse=True):
        normalized_alias = _normalize_grounding_text(alias)
        for match in re.finditer(re.escape(normalized_alias), text):
            before = text[max(0, match.start() - 10):match.start()]
            after = re.split(r"[.!?]", text[match.end():match.end() + 28], maxsplit=1)[0]
            optional_match = OPTIONAL_SCOPE_RE.search(after)
            negative_match = NEGATIVE_SCOPE_RE.search(after)
            positive_match = POSITIVE_SCOPE_RE.search(after)
            scoped_matches = [
                (candidate.start(), polarity)
                for candidate, polarity in (
                    (optional_match, "optional"),
                    (negative_match, "excluded"),
                    (positive_match, "positive"),
                )
                if candidate is not None
            ]
            if scoped_matches:
                polarities.add(min(scoped_matches, key=lambda item: item[0])[1])
            elif re.search(r"싫어하는|제외할|피하고\s*싶은", before):
                polarities.add("excluded")
            else:
                polarities.add("positive")
    return polarities


def _extract_explicit_profile_constraints(original: str) -> dict[str, list[str]]:
    extracted: dict[str, list[str]] = {
        "preferred_genres": [], "preferred_moods": [], "preferred_instruments": [],
        "preferred_vocals": [], "listening_contexts": [], "excluded_genres": [], "excluded_moods": [],
        "excluded_vocals": [], "excluded_lyrics": [], "optional_conditions": [],
    }
    exclusion_field = {
        "preferred_genres": "excluded_genres",
        "preferred_moods": "excluded_moods",
        "preferred_vocals": "excluded_vocals",
        "excluded_lyrics": "excluded_lyrics",
    }
    for field, terms in PROFILE_LEXICONS.items():
        for canonical, aliases in terms.items():
            if field == "preferred_vocals" and canonical == "보컬":
                # A generic occurrence inside 여성/남성 보컬 must not exclude both.
                gendered = any(alias in _normalize_grounding_text(original)
                               for alias in ("여성 보컬", "남성 보컬", "여자 보컬", "남자 보컬"))
                if gendered:
                    continue
            polarities = _mention_polarities(original, aliases)
            if "positive" in polarities and field != "excluded_lyrics":
                extracted[field].append(canonical)
            if "excluded" in polarities:
                target = exclusion_field.get(field)
                if target:
                    extracted[target].append(canonical)
                elif field == "preferred_instruments":
                    # The current schema has no excluded_instruments field; retain it
                    # in the compatibility dislike list during validation.
                    extracted.setdefault("disliked_elements", []).append(canonical)
            if "optional" in polarities:
                if field == "excluded_lyrics":
                    extracted["optional_conditions"].append(f"{canonical} 없음 허용")
                else:
                    extracted["optional_conditions"].append(f"{canonical} 허용")
    return {key: _dedupe_strings(values) for key, values in extracted.items()}


def _grounded_values(values: list[str], original: str) -> list[str]:
    return _dedupe_strings([value for value in values if _is_grounded_in_input(value, original)])


def validate_taste_profile(
    profile: TasteProfile, original: str, raw_profile: dict[str, Any] | None = None
) -> tuple[TasteProfile, dict[str, Any]]:
    """Reconcile LLM output with explicit lexical evidence from the user text."""
    extracted = _extract_explicit_profile_constraints(original)
    changes: list[str] = []
    conflicts: list[str] = []

    preferred: dict[str, list[str]] = {}
    for field in ("preferred_genres", "preferred_moods", "preferred_instruments", "preferred_vocals"):
        grounded = _grounded_values(list(getattr(profile, field)), original)
        if grounded != list(getattr(profile, field)):
            changes.append(f"removed_ungrounded:{field}")
        preferred[field] = _dedupe_strings([*grounded, *extracted.get(field, [])])

    contexts = [*profile.listening_contexts, *extracted.get("listening_contexts", [])]
    for field in ("preferred_instruments", "preferred_vocals"):
        kept: list[str] = []
        for value in preferred[field]:
            if _looks_like_listening_context(value):
                contexts.append(value)
                changes.append(f"moved_to_context:{field}:{value}")
            else:
                kept.append(value)
        preferred[field] = _dedupe_strings(kept)
    contexts = _grounded_values(contexts, original)

    excluded: dict[str, list[str]] = {}
    for field in ("excluded_genres", "excluded_moods", "excluded_vocals", "excluded_lyrics"):
        grounded = [
            value for value in _grounded_values(list(getattr(profile, field)), original)
            if "excluded" in _mention_polarities(original, (value,))
        ]
        if grounded != list(getattr(profile, field)):
            changes.append(f"removed_ungrounded:{field}")
        excluded[field] = _dedupe_strings([*grounded, *extracted.get(field, [])])

    optional = _dedupe_strings([*profile.optional_conditions, *extracted["optional_conditions"]])
    optional_concepts = {
        _normalize_grounding_text(
            value.removesuffix(" 없음 허용").removesuffix(" 허용")
        )
        for value in optional
    }
    for field, values in excluded.items():
        kept = [
            value for value in values
            if _normalize_grounding_text(value) not in optional_concepts
        ]
        if kept != values:
            changes.append(f"removed_optional_from_exclusion:{field}")
        excluded[field] = kept

    pairs = (
        ("preferred_genres", "excluded_genres"),
        ("preferred_moods", "excluded_moods"),
        ("preferred_vocals", "excluded_vocals"),
    )
    for preferred_field, excluded_field in pairs:
        excluded_norm = {_normalize_grounding_text(value) for value in excluded[excluded_field]}
        positive_norm = {_normalize_grounding_text(value) for value in extracted.get(preferred_field, [])}
        negative_norm = {_normalize_grounding_text(value) for value in extracted.get(excluded_field, [])}
        kept: list[str] = []
        for value in preferred[preferred_field]:
            normalized = _normalize_grounding_text(value)
            if normalized not in excluded_norm:
                kept.append(value)
            elif normalized in positive_norm and normalized in negative_norm:
                kept.append(value)
                conflicts.append(f"explicit_polarity_conflict:{value}")
            else:
                changes.append(f"removed_positive_conflict:{preferred_field}:{value}")
        preferred[preferred_field] = kept

    grounded_dislikes = [
        value for value in _grounded_values(profile.disliked_elements, original)
        if _normalize_grounding_text(value) not in optional_concepts
    ]
    compatibility_dislikes = _dedupe_strings([
        *grounded_dislikes,
        *excluded["excluded_genres"], *excluded["excluded_moods"],
        *excluded["excluded_vocals"], *excluded["excluded_lyrics"],
        *extracted.get("disliked_elements", []),
    ])
    unknown = list(profile.unknown_information)
    unknown.extend(f"확인 필요: {conflict.split(':', 1)[1]}" for conflict in conflicts)
    if not preferred["preferred_instruments"] and not any("악기" in value for value in unknown):
        unknown.append("선호 악기 미언급")
    if not preferred["preferred_vocals"] and not any(
        "보컬" in value or "목소리" in value for value in unknown
    ):
        unknown.append("선호 보컬 미언급")

    validated = profile.model_copy(update={
        **preferred,
        "listening_contexts": contexts,
        **excluded,
        "optional_conditions": optional,
        "disliked_elements": compatibility_dislikes,
        "unknown_information": _dedupe_strings(unknown),
    })
    diagnostics = {
        "raw_profile": raw_profile if isinstance(raw_profile, dict) else profile.model_dump(),
        "validated_profile": validated.model_dump(),
        "changes": _dedupe_strings(changes),
        "conflicts": _dedupe_strings(conflicts),
        "explicit_constraints": extracted,
    }
    return validated, diagnostics


def validate_taste_profile_categories(profile: TasteProfile, original: str) -> TasteProfile:
    """Backward-compatible profile-only wrapper for existing callers and tests."""
    return validate_taste_profile(profile, original)[0]


def _metadata_terms(song: dict[str, Any]) -> list[str]:
    """Return deterministic, display-safe title/tag fragments without prompt text."""
    return [item.term for item in _metadata_items(song)]


def _tag_values(song: dict[str, Any]) -> list[str]:
    values: list[Any] = []
    tags = song.get("tags")
    if isinstance(tags, list):
        values.extend(tags)
    elif isinstance(tags, str):
        values.extend(re.split(r"[,;|\n]+", tags))
    raw_tags = song.get("raw_tags")
    if isinstance(raw_tags, str):
        values.extend(re.split(r"[,;|\n]+", raw_tags))
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        clean = _clean_metadata_term(value)
        normalized = _normalize_grounding_text(clean)
        if clean and normalized not in seen:
            result.append(clean)
            seen.add(normalized)
    return result


def _metadata_items(song: dict[str, Any]) -> list[EvidenceItem]:
    items = [EvidenceItem(term=tag, source_type="tag", matched_preference=None,
                          match_basis="metadata_only") for tag in _tag_values(song)]
    title = _clean_metadata_term(song.get("title"))
    if title and _normalize_grounding_text(title) not in {
        _normalize_grounding_text(item.term) for item in items
    }:
        items.append(EvidenceItem(term=title, source_type="title", matched_preference=None,
                                  match_basis="metadata_only"))
    return items


def _token_sequence_contains(container: str, phrase: str) -> bool:
    container_tokens = WORD_RE.findall(_normalize_grounding_text(container))
    phrase_tokens = WORD_RE.findall(_normalize_grounding_text(phrase))
    if not phrase_tokens or len(phrase_tokens) > len(container_tokens):
        return False
    width = len(phrase_tokens)
    return any(container_tokens[index:index + width] == phrase_tokens
               for index in range(len(container_tokens) - width + 1))


def _matching_tag_fragment(tag: str, phrase: str) -> str:
    original_tokens = WORD_RE.findall(_clean_metadata_term(tag))
    normalized_tokens = [_normalize_grounding_text(token) for token in original_tokens]
    phrase_tokens = WORD_RE.findall(_normalize_grounding_text(phrase))
    width = len(phrase_tokens)
    for index in range(len(normalized_tokens) - width + 1):
        if normalized_tokens[index:index + width] == phrase_tokens:
            return " ".join(original_tokens[index:index + width])
    return _clean_metadata_term(phrase)


def _tag_evidence_for_preferences(
    song: dict[str, Any], preferences: list[str]
) -> list[EvidenceItem]:
    """Match only tag token boundaries or an explicit Korean-English lexical map."""
    tags = _tag_values(song)
    result: list[EvidenceItem] = []
    seen: set[tuple[str, str]] = set()
    for raw_preference in preferences:
        preference = _clean_metadata_term(raw_preference, max_length=80)
        normalized_preference = _normalize_grounding_text(preference)
        if not preference or normalized_preference in GENERIC_PREFERENCE_TERMS:
            continue
        candidates: list[tuple[str, Literal["exact_tag", "verified_mapping"]]] = [
            (preference, "exact_tag")
        ]
        candidates.extend(
            (mapped, "verified_mapping")
            for mapped in VERIFIED_TAG_MAPPINGS.get(normalized_preference, ())
        )
        for tag in tags:
            for candidate, basis in candidates:
                if not _token_sequence_contains(tag, candidate):
                    continue
                tag_tokens = set(WORD_RE.findall(_normalize_grounding_text(tag)))
                candidate_normalized = _normalize_grounding_text(candidate)
                if (
                    basis == "verified_mapping"
                    and candidate_normalized in AMBIGUOUS_MOOD_MODIFIERS
                    and tag_tokens & INSTRUMENT_TAG_WORDS
                    and not tag_tokens & MOOD_CONTEXT_WORDS
                ):
                    # "soft trumpet" describes an instrument instruction, not
                    # necessarily the overall mood of the song metadata.
                    continue
                key = (_normalize_grounding_text(candidate), normalized_preference)
                if key in seen:
                    continue
                result.append(EvidenceItem(
                    term=_matching_tag_fragment(tag, candidate),
                    source_type="tag",
                    matched_preference=preference,
                    match_basis=basis,
                ))
                seen.add(key)
    return result


def build_evidence_plan(item: RankedSong, profile: TasteProfile) -> EvidencePlan:
    """Select factual evidence in code; the LLM cannot add to this allowlist."""
    relevant = _tag_evidence_for_preferences(item.song, profile.positives())
    disliked_evidence = _tag_evidence_for_preferences(
        item.song, _dedupe_strings([*profile.disliked_elements, *profile.exclusions()])
    )
    disliked_terms = {_normalize_grounding_text(evidence.term) for evidence in disliked_evidence}
    relevant = [
        evidence for evidence in relevant
        if _normalize_grounding_text(evidence.term) not in disliked_terms
    ]
    if relevant:
        selected = relevant[:3]
        return EvidencePlan(
            song_id=str(item.song["song_id"]),
            evidence_terms=[evidence.term for evidence in selected],
            evidence_items=selected,
            matched_preferences=_dedupe_strings([
                evidence.matched_preference or "" for evidence in selected
            ])[:6],
            grounding_status="preference_match",
        )
    safe_metadata: list[EvidenceItem] = []
    for candidate in _metadata_items(item.song):
        if candidate.source_type == "tag" and any(
            _token_sequence_contains(candidate.term, disliked.term)
            for disliked in disliked_evidence
        ):
            continue
        safe_metadata.append(candidate)
    if safe_metadata:
        selected = safe_metadata[:2]
        return EvidencePlan(
            song_id=str(item.song["song_id"]),
            evidence_terms=[evidence.term for evidence in selected],
            evidence_items=selected,
            matched_preferences=[],
            grounding_status="metadata_only",
        )
    return EvidencePlan(
        song_id=str(item.song["song_id"]),
        evidence_terms=[],
        evidence_items=[],
        matched_preferences=[],
        grounding_status="metadata_missing",
    )


def normalize_preference_text(text: str) -> str:
    normalized = " ".join(str(text).strip().split())
    if not normalized:
        raise RecommendationInputError("음악 취향을 한 문장 이상 입력해 주세요.")
    if len(normalized) > MAX_PREFERENCE_LENGTH:
        raise RecommendationInputError(f"취향 설명은 {MAX_PREFERENCE_LENGTH}자 이내로 입력해 주세요.")
    if any(ord(character) < 32 for character in normalized):
        raise RecommendationInputError("제어 문자가 포함된 입력은 사용할 수 없습니다.")
    return normalized


def _terms(values: list[str]) -> list[str]:
    terms: list[str] = []
    for value in values:
        compact = value.casefold().strip()
        if len(compact) >= 2 and compact not in terms:
            terms.append(compact)
        for token in WORD_RE.findall(compact):
            if len(token) >= 2 and token not in terms:
                terms.append(token)
    return terms


def _constraint_uncertainties(profile: TasteProfile) -> list[str]:
    notes: list[str] = []
    if profile.excluded_vocals:
        notes.append("충돌 보컬 태그는 제외했지만 보컬 부재 자체는 메타데이터만으로 확인되지 않음")
    if profile.excluded_lyrics:
        notes.append("충돌 가사 태그는 제외했지만 가사 부재·내용은 메타데이터만으로 확인되지 않음")
    return notes


def rerank_candidates(
    candidates: list[tuple[dict[str, Any], float]], profile: TasteProfile, limit: int
) -> list[RankedSong]:
    """Deterministic metadata-grounded dislike penalty and greedy diversity."""
    pool: list[dict[str, Any]] = []
    # Retrieve sources may overlap. A song ID is one result, never two slots.
    # Nonfinite scores must not poison greedy ordering.
    unique: dict[str, tuple[dict[str, Any], float]] = {}
    for song, similarity in candidates:
        song_id = song.get("song_id")
        if not isinstance(song_id, str) or not song_id.strip():
            continue
        try:
            score = float(similarity)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(score):
            continue
        if song_id not in unique or score > unique[song_id][1]:
            unique[song_id] = (song, score)
    for song, similarity in unique.values():
        hard_conflicts = _tag_evidence_for_preferences(song, profile.exclusions())
        if hard_conflicts:
            # Explicit exclusions are hard constraints. Do not silently reinsert
            # a conflicting song merely to fill the requested result count.
            continue
        positive_evidence = _tag_evidence_for_preferences(song, profile.positives())
        dislike_evidence = _tag_evidence_for_preferences(song, profile.disliked_elements)
        positive_matches = _dedupe_strings([
            evidence.matched_preference or "" for evidence in positive_evidence
        ])
        dislike_matches = _dedupe_strings([
            evidence.matched_preference or "" for evidence in dislike_evidence
        ])
        boost = min(0.12, len(positive_matches) * 0.025)
        penalty = min(0.60, len(dislike_matches) * 0.22)
        pool.append({
            "song": song,
            "similarity": float(similarity),
            "boost": boost,
            "penalty": penalty,
            "positive_matches": positive_matches,
            "dislike_matches": dislike_matches,
            "base": float(similarity) + boost - penalty,
        })

    chosen: list[RankedSong] = []
    used_creators: set[str] = set()
    used_tags: set[str] = set()
    while pool and len(chosen) < limit:
        best_index = 0
        best_tuple: tuple[float, float, str] | None = None
        best_diversity = 0.0
        for index, item in enumerate(pool):
            song = item["song"]
            creator = str(song.get("creator_id") or song.get("creator_name") or "").casefold()
            tags = {tag.casefold() for tag in song.get("tags", [])}
            creator_penalty = 0.08 if creator and creator in used_creators else 0.0
            overlap_penalty = min(0.08, len(tags & used_tags) * 0.015)
            diversity_penalty = creator_penalty + overlap_penalty
            score = item["base"] - diversity_penalty
            key = (score, item["similarity"], str(song.get("song_id", "")))
            if best_tuple is None or key > best_tuple:
                best_tuple = key
                best_index = index
                best_diversity = diversity_penalty
        item = pool.pop(best_index)
        song = item["song"]
        creator = str(song.get("creator_id") or song.get("creator_name") or "").casefold()
        if creator:
            used_creators.add(creator)
        used_tags.update(tag.casefold() for tag in song.get("tags", []))
        chosen.append(RankedSong(
            song=song,
            semantic_similarity=item["similarity"],
            preference_boost=item["boost"],
            dislike_penalty=item["penalty"],
            diversity_penalty=best_diversity,
            final_score=item["base"] - best_diversity,
            matched_preferences=item["positive_matches"],
            matched_dislikes=item["dislike_matches"],
        ))
    return chosen


class RecommendationService:
    def __init__(self, llm: JsonLLM | None = None, semantic: Any = None) -> None:
        self.llm = llm or LocalLlamaServerClient()
        self.semantic = semantic or semantic_service

    def status(self) -> dict[str, Any]:
        llm_status = self.llm.status() if hasattr(self.llm, "status") else {"available": True}
        semantic_status = self.semantic.artifact_status()
        return {
            "available": bool(llm_status.get("available") and semantic_status.get("available")),
            "llm": llm_status,
            "semantic": semantic_status,
            "scope": "STEP 9 pilot sample",
            "sample_size": 5_000,
        }

    def _analyze_taste_with_diagnostics(
        self, text: str
    ) -> tuple[TasteProfile, float, dict[str, Any]]:
        normalized = normalize_preference_text(text)
        system = (
            "당신은 음악 취향 정보 추출기다. 사용자가 직접 말한 표현만 보존해 분류하고 추측하지 않는다. "
            "preferred_genres는 재즈·록·힙합 같은 음악 장르, preferred_moods는 잔잔한·몽환적인 같은 분위기, "
            "preferred_instruments는 피아노·기타·드럼처럼 소리를 내는 악기, preferred_vocals는 여성 보컬·남성 보컬·허밍처럼 "
            "사용자가 원하는 목소리 특성만 넣고 무보컬은 넣지 않는다. listening_contexts는 시간·날씨·장소·활동·동행 상황이다. "
            "예: '비 오는 밤에 혼자 산책'은 listening_contexts이고 악기나 보컬이 아니다. "
            "예: '피아노와 여성 보컬'은 각각 preferred_instruments와 preferred_vocals이다. "
            "excluded_genres, excluded_moods, excluded_vocals, excluded_lyrics에는 반드시 제외하거나 싫다고 한 조건을 종류별로 넣는다. "
            "disliked_elements에는 이 제외 조건의 원문 표현을 호환용으로 함께 넣는다. 무보컬은 excluded_vocals이고 무가사는 "
            "excluded_lyrics이며 서로 다르다. '없어도 괜찮다/있어도 괜찮다'는 필수 제외가 아니므로 optional_conditions에 넣는다. "
            "예: '여성 보컬은 싫고 잔잔한 재즈'는 재즈·잔잔한을 선호하고 여성 보컬만 제외한다. "
            "예: '잔잔한 음악은 싫고 드럼이 강한 빠른 록'은 잔잔한을 excluded_moods에, 드럼·빠른·록을 선호에 넣는다. "
            "예: '가사는 없어도 되지만 여성 보컬 허밍은 좋아'는 가사 제외가 아니라 optional_conditions이며 여성 보컬·허밍은 선호다. "
            "언급되지 않은 악기·보컬·장르는 빈 배열로 둔다. "
            "확인할 수 없는 범주는 unknown_information에 '선호 악기 미언급'처럼 기록한다. 선호와 비선호를 혼동하지 말고 "
            "사용자 표현을 다른 단어로 바꾸지 않으며 JSON 외 텍스트를 출력하지 않는다."
        )
        raw, elapsed = self.llm.complete_json(
            system=system,
            user=f"사용자 원문:\n{normalized}",
            schema=TasteProfile.model_json_schema(),
            max_tokens=500,
        )
        try:
            profile = TasteProfile.model_validate(raw)
        except ValidationError as exc:
            raise RecommendationError("LLM 취향 분석 결과가 정해진 JSON 구조와 맞지 않습니다.") from exc
        profile, diagnostics = validate_taste_profile(profile, normalized, raw)
        if not profile.positives() and not profile.exclusions():
            raise RecommendationInputError("추천에 사용할 선호 또는 제외 조건을 찾지 못했습니다.")
        return profile, elapsed, diagnostics

    def analyze_taste(self, text: str) -> tuple[TasteProfile, float]:
        profile, elapsed, _ = self._analyze_taste_with_diagnostics(text)
        return profile, elapsed

    @staticmethod
    def _retrieval_query(profile: TasteProfile, original: str) -> str:
        positive = profile.positives()
        return " ".join(positive) if positive else original

    @staticmethod
    def _validate_explanations(batch: ExplanationBatch, ranked: list[RankedSong]) -> dict[str, Explanation]:
        """Compatibility validator for already-resolved explanations."""
        allowed = {item.song["song_id"]: item.song for item in ranked}
        if len(batch.explanations) != len(allowed):
            raise RecommendationError("LLM 추천 설명 수가 추천 곡 수와 일치하지 않습니다.")
        result: dict[str, Explanation] = {}
        for explanation in batch.explanations:
            song = allowed.get(explanation.song_id)
            if song is None or explanation.song_id in result:
                raise RecommendationError("LLM이 허용되지 않은 곡 ID를 추천 설명에 포함했습니다.")
            evidence_source = [_normalize_grounding_text(term) for term in _metadata_terms(song)]
            evidence = [_clean_metadata_term(term) for term in explanation.evidence_terms if str(term).strip()]
            if not evidence or any(
                not any(_normalize_grounding_text(term) in source for source in evidence_source)
                for term in evidence
            ):
                raise RecommendationError("추천 설명의 근거 태그가 실제 메타데이터와 일치하지 않습니다.")
            if PROHIBITED_LISTENING_CLAIMS.search(explanation.reason):
                raise RecommendationError("추천 설명이 실제 음원을 들은 것처럼 표현되었습니다.")
            result[explanation.song_id] = explanation.model_copy(update={"evidence_terms": evidence})
        return result

    @staticmethod
    def _fallback_explanation(
        plan: EvidencePlan, fallback_reason: str, fallback_detail: str | None = None
    ) -> Explanation:
        if plan.grounding_status == "preference_match":
            primary = plan.evidence_items[0]
            preference = primary.matched_preference or "입력 취향"
            if primary.match_basis == "verified_mapping":
                reason = (
                    f"확인된 '{primary.term}' 태그는 요청한 '{preference}' 조건과 "
                    "의미상 관련된 태그입니다."
                )
            else:
                reason = f"확인된 '{primary.term}' 태그가 요청한 '{preference}' 표현과 정확히 일치합니다."
        elif plan.grounding_status == "metadata_only":
            primary = plan.evidence_items[0]
            source_label = "태그" if primary.source_type == "tag" else "제목"
            reason = (
                f"확인된 {source_label}은 '{primary.term}'이지만, 요청 취향과의 직접 관련성은 "
                "제목·태그만으로 확인하기 어렵습니다."
            )
        else:
            reason = "제목·태그 메타데이터가 부족해 요청 취향과의 관련성을 구체적으로 설명하기 어렵습니다."
        return Explanation(
            song_id=plan.song_id,
            reason=reason,
            evidence_terms=plan.evidence_terms,
            evidence_details=[{
                "term": item.term,
                "source_type": item.source_type,
                "matched_preference": item.matched_preference,
                "match_basis": item.match_basis,
            } for item in plan.evidence_items],
            source="metadata_fallback",
            grounding_status=plan.grounding_status,
            fallback_reason=fallback_reason,
            fallback_detail=fallback_detail,
        )

    @staticmethod
    def _validate_reason_draft(
        draft: ReasonDraft, plan: EvidencePlan, profile: TasteProfile
    ) -> Explanation:
        if plan.grounding_status != "preference_match" or not plan.evidence_terms:
            raise ReasonValidationError("no_preference_match", "취향과 직접 연결되는 검증 근거가 없습니다.")
        if PROHIBITED_LISTENING_CLAIMS.search(draft.reason):
            raise ReasonValidationError("prohibited_listening_claim", "추천 설명이 실제 음원을 들은 것처럼 표현되었습니다.")
        if SPECIAL_MODEL_TOKEN_RE.search(draft.reason):
            raise ReasonValidationError("special_token_contamination", "추천 설명에 비정상 특수 토큰이 포함되었습니다.")
        if INTERNAL_REASON_TERMS.search(draft.reason):
            raise ReasonValidationError("internal_term_exposed", "추천 설명에 내부 변수명이 노출되었습니다.")
        if UNNATURAL_REASON_RE.search(draft.reason):
            raise ReasonValidationError("unnatural_korean", "추천 설명의 한국어 문장 연결이 부자연스럽습니다.")
        if "\n" in draft.reason or "\r" in draft.reason or SUSPICIOUS_REASON_FRAGMENT.search(draft.reason):
            raise ReasonValidationError("malformed_fragment", "추천 설명에 JSON 조각 또는 비정상 구분자가 포함되었습니다.")
        clean_reason = " ".join(draft.reason.strip().split())
        normalized_reason = _normalize_grounding_text(draft.reason)
        if not any(_normalize_grounding_text(term) in normalized_reason for term in plan.evidence_terms):
            raise ReasonValidationError("missing_program_evidence", "추천 설명에 프로그램이 확정한 실제 메타데이터 근거가 없습니다.")
        referenced_items = [
            item for item in plan.evidence_items
            if _normalize_grounding_text(item.term) in normalized_reason
        ]
        if not referenced_items:
            raise ReasonValidationError("missing_evidence_source", "추천 설명의 근거 출처를 확인할 수 없습니다.")
        for item in referenced_items:
            expected_label = "태그" if item.source_type == "tag" else "제목"
            wrong_label = "제목" if item.source_type == "tag" else "태그"
            normalized_term = re.escape(_normalize_grounding_text(item.term))
            mislabeled = bool(re.search(
                rf"(?:{normalized_term}.{{0,12}}{wrong_label}|{wrong_label}.{{0,12}}{normalized_term})",
                normalized_reason,
            ))
            if expected_label not in clean_reason or mislabeled:
                raise ReasonValidationError("wrong_evidence_source", "추천 설명이 제목과 태그 출처를 잘못 표현했습니다.")
            if item.matched_preference and (
                _normalize_grounding_text(item.matched_preference) not in normalized_reason
            ):
                raise ReasonValidationError("missing_preference_reference", "추천 설명이 연결 대상인 사용자 취향을 명시하지 않았습니다.")
        reason_without_edge_punctuation = normalized_reason.strip(" .,!?'\"`“”‘’")
        if any(
            reason_without_edge_punctuation == _normalize_grounding_text(term).strip(" .,!?'\"`“”‘’")
            for term in plan.evidence_terms
        ):
            raise ReasonValidationError("metadata_copy_only", "추천 설명이 곡 제목이나 태그를 그대로 복사했을 뿐입니다.")
        if not re.search(r"[가-힣]", clean_reason) or not KOREAN_SENTENCE_ENDING.search(clean_reason):
            raise ReasonValidationError("incomplete_korean_sentence", "추천 설명이 완결된 한국어 문장이 아닙니다.")
        if len(WORD_RE.findall(clean_reason)) < 3:
            raise ReasonValidationError("reason_too_short", "추천 설명이 메타데이터와 취향의 관련성을 설명하기에 너무 짧습니다.")
        if not any(word in clean_reason for word in REASON_RELATION_WORDS):
            raise ReasonValidationError("missing_relationship", "추천 설명이 실제 근거와 사용자 취향의 관계를 설명하지 않습니다.")
        residual = normalized_reason
        for term in sorted(plan.evidence_terms, key=len, reverse=True):
            residual = residual.replace(_normalize_grounding_text(term), " ", 1)
        if len(WORD_RE.findall(residual)) < 2:
            raise ReasonValidationError("evidence_copy_only", "추천 설명이 근거를 복사했을 뿐 관련성을 설명하지 않습니다.")
        disliked = [term for term in _terms(profile.disliked_elements) if term not in GENERIC_PREFERENCE_TERMS]
        if any(term in normalized_reason for term in disliked):
            raise ReasonValidationError("disliked_term_used", "추천 설명이 비선호 요소를 긍정 근거로 사용할 위험이 있습니다.")
        return Explanation(
            song_id=draft.song_id,
            reason=draft.reason,
            evidence_terms=plan.evidence_terms,
            evidence_details=[{
                "term": item.term,
                "source_type": item.source_type,
                "matched_preference": item.matched_preference,
                "match_basis": item.match_basis,
            } for item in plan.evidence_items],
            source="qwen",
            grounding_status=plan.grounding_status,
        )

    def _explain(self, profile: TasteProfile, ranked: list[RankedSong]) -> tuple[dict[str, Explanation], float]:
        started = time.perf_counter()
        plans = {item.song["song_id"]: build_evidence_plan(item, profile) for item in ranked}
        resolved: dict[str, Explanation] = {}
        unresolved: set[str] = set()
        for song_id, plan in plans.items():
            if plan.grounding_status == "preference_match":
                unresolved.add(song_id)
            else:
                reason = "no_verified_preference_match" if plan.evidence_terms else "metadata_missing"
                resolved[song_id] = self._fallback_explanation(plan, reason)

        if not unresolved:
            return resolved, (time.perf_counter() - started) * 1_000

        system = (
            "당신은 한국어 음악 추천 설명 작성기다. 입력에는 프로그램이 검증한 근거 값, 출처 유형(title 또는 tag), "
            "연결된 사용자 선호와 매칭 방식이 제공된다. 내부 필드명은 절대 출력하지 않는다. 근거를 새로 만들지 말고 "
            "song_id와 reason만 출력한다. reason에는 검증 근거 값과 연결된 사용자 선호를 철자 그대로 포함한다. "
            "source_type이 tag면 반드시 '태그', title이면 반드시 '제목'이라고 부른다. 제목을 태그라고 부르지 않는다. "
            "제목의 밤·비 같은 단어만으로 음악 분위기를 단정하지 않는다. 한·영 의미 대응 근거는 실제 청취 결과가 아니라 "
            "확인된 태그 표현의 관계로만 자연스럽게 설명한다. 매칭 방식이나 내부 구현 용어를 사용자 문장에 쓰지 않는다. "
            "사용자 취향 문장을 곡의 제목이나 태그라고 말하지 않는다. "
            "disliked_elements를 추천 근거로 사용하지 않는다. 실제 청취·음질·가창력·가사 내용을 "
            "추측하지 않는다. 곡 제목만 복사하거나 JSON 조각·목록을 쓰지 말고, 실제 근거와 사용자의 선호가 어떻게 연결되는지 "
            "설명하는 짧고 완결된 한국어 한 문장을 작성한다. 문장은 '다.' 또는 '요.' 형태로 끝낸다. 제공된 song_id를 바꾸거나 추가하지 않는다. "
            "정상 형식 예시는 {\"explanations\":[{\"song_id\":\"입력과 같은 ID\",\"reason\":\"soft 태그는 요청한 잔잔한 분위기와 관련 있습니다.\"}]}이다. "
            "예시의 soft나 문장을 복사하지 말고 현재 곡에 제공된 검증 근거만 사용한다."
        )
        ranked_by_id = {str(item.song["song_id"]): item for item in ranked}
        failure_codes: dict[str, str] = {}
        # One eligible song per request keeps the prompt/output small under the
        # school's 2048-token context and makes the retry genuinely per-song.
        for song_id in [str(item.song["song_id"]) for item in ranked if str(item.song["song_id"]) in unresolved]:
            item = ranked_by_id[song_id]
            plan = plans[song_id]
            song_payload = {
                "song_id": song_id,
                "title": item.song.get("title", ""),
                "tags": item.song.get("tags", []),
                "verified_evidence": [{
                    "value": evidence.term,
                    "source_type": evidence.source_type,
                    "matched_preference": evidence.matched_preference,
                    "match_basis": evidence.match_basis,
                } for evidence in plan.evidence_items],
            }
            for attempt in range(2):
                user = json.dumps(
                    {"taste_profile": profile.model_dump(), "songs": [song_payload]},
                    ensure_ascii=False,
                )
                if attempt:
                    user += (
                        "\n이전 출력이 검증에 실패했다. 곡 제목만 복사하지 말고, 제공된 song_id와 "
                        "검증 근거의 값·출처 유형·연결된 선호를 정확히 사용해 한 문장만 다시 작성하라. 내부 필드명은 쓰지 마라."
                    )
                try:
                    raw, _ = self.llm.complete_json(
                        system=system,
                        user=user,
                        schema=ReasonDraftBatch.model_json_schema(),
                        max_tokens=256,
                    )
                except LLMStructuredOutputError:
                    diagnostic = getattr(self.llm, "last_response_diagnostics", {})
                    failure_codes[song_id] = str(
                        diagnostic.get("error_code") or "structured_output_invalid"
                    )
                    LOGGER.info(
                        "Recommendation explanation response rejected: code=%s attempt=%s",
                        failure_codes[song_id], attempt + 1,
                    )
                    continue
                raw_rows = raw.get("explanations") if isinstance(raw, dict) else None
                if not isinstance(raw_rows, list) or len(raw_rows) != 1:
                    failure_codes[song_id] = "invalid_explanation_count"
                    continue
                try:
                    draft = ReasonDraft.model_validate(raw_rows[0])
                except ValidationError:
                    failure_codes[song_id] = "invalid_explanation_schema"
                    continue
                if draft.song_id != song_id:
                    failure_codes[song_id] = "unexpected_song_id"
                    continue
                try:
                    resolved[song_id] = self._validate_reason_draft(draft, plan, profile)
                except ReasonValidationError as exc:
                    failure_codes[song_id] = exc.code
                    LOGGER.info(
                        "Recommendation reason rejected: code=%s attempt=%s",
                        exc.code, attempt + 1,
                    )
                    continue
                unresolved.remove(song_id)
                failure_codes.pop(song_id, None)
                break

        for song_id in unresolved:
            failure = failure_codes.get(song_id, "grounding_validation_failed")
            resolved[song_id] = self._fallback_explanation(
                plans[song_id], "llm_grounding_validation_failed", f"llm_{failure}"
            )
        return resolved, (time.perf_counter() - started) * 1_000

    def recommend(self, text: str, limit: int = DEFAULT_RESULT_COUNT) -> dict[str, Any]:
        total_started = time.perf_counter()
        normalized = normalize_preference_text(text)
        limit = max(5, min(int(limit), MAX_RESULT_COUNT))
        profile, analysis_ms, profile_diagnostics = self._analyze_taste_with_diagnostics(normalized)
        query = self._retrieval_query(profile, normalized)
        try:
            semantic_result = self.semantic.search(query, page=1, page_size=RETRIEVAL_COUNT)
        except (SemanticUnavailableError, SemanticQueryError) as exc:
            raise RecommendationError(str(exc)) from exc
        hit_ids = [hit.song_id for hit in semantic_result.hits]
        if len(hit_ids) != len(set(hit_ids)):
            raise RecommendationError("의미검색 결과에 중복 곡 ID가 있어 추천을 안전하게 계속할 수 없습니다.")
        rows = songs_by_ids(hit_ids)
        missing_ids = [song_id for song_id in hit_ids if song_id not in rows]
        if missing_ids:
            raise RecommendationError("의미검색 결과와 카탈로그의 곡 ID 연결이 일치하지 않습니다.")
        candidates = [(rows[hit.song_id], hit.similarity) for hit in semantic_result.hits]
        hard_conflict_ids = [
            song["song_id"] for song, _ in candidates
            if _tag_evidence_for_preferences(song, profile.exclusions())
        ]
        ranked = rerank_candidates(candidates, profile, limit)
        if not ranked:
            raise RecommendationError(
                "명시한 제외 조건과 충돌하지 않는 후보를 찾지 못했습니다. 조건을 완화하거나 다른 표현으로 다시 검색해 주세요."
            )
        explanations, explanation_ms = self._explain(profile, ranked)
        songs: list[dict[str, Any]] = []
        for index, item in enumerate(ranked, start=1):
            song = dict(item.song)
            explanation = explanations[song["song_id"]]
            song.update({
                "recommendation_rank": index,
                "semantic_similarity": round(item.semantic_similarity, 6),
                "personalized_score": round(item.final_score, 6),
                "matched_preferences": item.matched_preferences,
                "matched_dislikes": item.matched_dislikes,
                "recommendation_reason": explanation.reason,
                "evidence_terms": explanation.evidence_terms,
                "evidence_details": explanation.evidence_details,
                "recommendation_reason_source": explanation.source,
                "grounding_status": explanation.grounding_status,
                "recommendation_fallback_reason": explanation.fallback_reason,
                "recommendation_fallback_detail": explanation.fallback_detail,
                "constraint_uncertainties": _constraint_uncertainties(profile),
            })
            songs.append(song)
        llm_explanation_count = sum(song["recommendation_reason_source"] == "qwen" for song in songs)
        fallback_explanation_count = len(songs) - llm_explanation_count
        fallback_reasons: dict[str, int] = {}
        for song in songs:
            reason = song.get("recommendation_fallback_detail") or song.get("recommendation_fallback_reason")
            if reason:
                fallback_reasons[reason] = fallback_reasons.get(reason, 0) + 1
        return {
            "input": normalized,
            "profile": profile.model_dump(),
            "taste_validation": profile_diagnostics,
            "retrieval_query": query,
            "songs": songs,
            "scope": "STEP 9 pilot sample",
            "sample_size": 5_000,
            "model": {"id": getattr(self.llm, "model_id", MODEL_ID), "revision": MODEL_REVISION},
            "explanation_status": {
                "llm_count": llm_explanation_count,
                "fallback_count": fallback_explanation_count,
                "fallback_used": fallback_explanation_count > 0,
            },
            "explanation_diagnostics": {"fallback_reasons": fallback_reasons},
            "constraint_status": {
                "requested_count": limit,
                "returned_count": len(songs),
                "hard_conflict_candidates_excluded": len(hard_conflict_ids),
                "result_shortfall": len(songs) < limit,
                "absence_is_not_proven_by_missing_tags": bool(
                    profile.excluded_vocals or profile.excluded_lyrics
                ),
            },
            "timing_ms": {
                "taste_analysis": round(analysis_ms, 3),
                "semantic_search": round(semantic_result.total_ms, 3),
                "explanations": round(explanation_ms, 3),
                "total": round((time.perf_counter() - total_started) * 1_000, 3),
            },
            "notice": (
                "제목·태그 메타데이터 기반 추천이며 실제 음질·가창력·음악 품질 평가는 아닙니다. "
                "태그에 충돌 정보가 없더라도 보컬·가사 부재가 확인된 것은 아닙니다."
            ),
        }


recommendation_service = RecommendationService()
