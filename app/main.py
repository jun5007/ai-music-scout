"""FastAPI application for the local-only AI Music Scout website."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from urllib.parse import urlencode
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.database import (
    DB_PATH,
    SEARCH_DB_PATH,
    MAX_PAGE,
    PAGE_SIZE,
    POPULAR_GENRES,
    SORT_OPTIONS,
    catalog_stats,
    search_songs,
    songs_by_ids,
)
from app.semantic_search import (
    EXPECTED_SAMPLE_SIZE,
    MAX_QUERY_LENGTH,
    SemanticQueryError,
    SemanticUnavailableError,
    semantic_service,
)
from app.evaluation import (
    EvaluationUnavailableError,
    EvaluationValidationError,
    evaluation_service,
)
from app.player_pilot import PlayerPilotConfigError, player_pilot_service
from app.local_audio import LocalAudioConfigError, local_audio_registry
from app.recommendation import (
    MAX_PREFERENCE_LENGTH,
    RecommendationError,
    RecommendationInputError,
    recommendation_service,
)
from app.community import CommunityValidationError, community_service
from app.battle import BattleValidationError, battle_service
from app.mentors import analyze_song
from app.dance import create_plan
from app.vlm_dance import mock_analysis, vlm_runtime_status


APP_ROOT = Path(__file__).resolve().parent
app = FastAPI(
    title="AI Music Scout",
    description="Portfolio AI project — 로컬 음악 탐색 MVP",
    version="0.2.0",
)
app.mount("/static", StaticFiles(directory=APP_ROOT / "static"), name="static")
templates = Jinja2Templates(directory=APP_ROOT / "templates")


class SecurityHeadersMiddleware:
    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                path = scope.get("path", "")
                if path == "/player-pilot":
                    csp = (
                        b"default-src 'self'; style-src 'self'; "
                        b"script-src 'self' https://w.soundcloud.com; "
                        b"img-src 'self' data:; connect-src 'self'; "
                        b"frame-src https://w.soundcloud.com; object-src 'none'; "
                        b"base-uri 'self'; form-action 'self'"
                    )
                else:
                    csp = b"default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'; frame-src 'none'; object-src 'none'; base-uri 'self'; form-action 'self'"
                headers.extend(
                    [
                        (b"content-security-policy", csp),
                        (b"referrer-policy", b"no-referrer"),
                        (b"x-content-type-options", b"nosniff"),
                        (b"x-frame-options", b"DENY"),
                    ]
                )
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(SecurityHeadersMiddleware)


class RatingSubmission(BaseModel):
    query_id: str
    judgments: dict[str, int | str] = Field(default_factory=dict)
    listening: dict[str, dict[str, bool | str]] = Field(default_factory=dict)


class RecommendationRequest(BaseModel):
    preference: str = Field(min_length=1, max_length=MAX_PREFERENCE_LENGTH)
    limit: int = Field(default=8, ge=5, le=10)


class CommunityRatingRequest(BaseModel):
    song_id: str = Field(min_length=1, max_length=64)
    rater_id: str = Field(min_length=36, max_length=36)
    score: int = Field(ge=1, le=5)


class BattleVoteRequest(BaseModel):
    battle_id: str = Field(min_length=1, max_length=80)
    voter_id: str = Field(min_length=36, max_length=36)
    choice: str = Field(min_length=1, max_length=1)
    reason: str = Field(default="", max_length=300)


class SongToolRequest(BaseModel):
    song_id: str = Field(min_length=1, max_length=64)


class DanceRequest(SongToolRequest):
    style: str = Field(default="easy", max_length=16)
    difficulty: str = Field(default="easy", max_length=16)
    analysis_mode: str = Field(default="metadata", max_length=24)


def _selection_song(song: dict) -> dict:
    return {
        "song_id": song["song_id"],
        "title": song["title"],
        "creator_name": song["creator_name"],
        "creator_handle": song.get("creator_handle"),
        "tags": song.get("tags", []),
        "play_range": song.get("play_range", "—"),
        "upvote_range": song.get("upvote_range", "—"),
        "ko_candidate": bool(song.get("ko_candidate")),
    }


def _validated_selected_song(song_id: str) -> tuple[dict | None, str | None]:
    normalized = song_id.strip()
    if not normalized:
        return None, None
    try:
        normalized = str(UUID(normalized))
    except ValueError:
        return None, "전달된 곡 정보가 올바르지 않습니다. 음악을 다시 검색해 선택해 주세요."
    song = songs_by_ids([normalized]).get(normalized)
    if song is None:
        return None, "공개 상태이고 충돌이 없는 카탈로그 곡을 찾을 수 없습니다."
    return _selection_song(song), None


@app.get("/api/song-selection/search")
def api_song_selection_search(
    q: str = Query(min_length=1, max_length=100),
    limit: int = Query(default=8, ge=1, le=10),
):
    normalized = " ".join(q.strip().split())
    if len(normalized) < 2:
        raise HTTPException(status_code=400, detail="검색어를 두 글자 이상 입력해 주세요.")
    result = search_songs(query=normalized, page=1, page_size=limit, sort="play_desc")
    return {
        "songs": [_selection_song(song) for song in result.songs[:limit]],
        "query": normalized,
        "limit": limit,
        "has_more": result.has_next,
        "elapsed_ms": round(result.elapsed_ms, 2),
        "strategy": result.strategy,
    }


@app.get("/api/song-selection/{song_id}")
def api_song_selection_detail(song_id: str):
    song, error = _validated_selected_song(song_id)
    if song is None:
        raise HTTPException(status_code=404 if error and "찾을 수" in error else 400, detail=error or "곡을 선택해 주세요.")
    return {"song": song}


@app.get("/charts", response_class=HTMLResponse)
async def chart_page(request: Request, song_id: str = Query(default="", max_length=64)):
    selected_song, selection_error = _validated_selected_song(song_id)
    return templates.TemplateResponse(
        request=request,
        name="charts.html",
        context={"chart": community_service.chart(), "selected_song": selected_song, "selection_error": selection_error},
    )


@app.get("/api/community/chart")
def api_community_chart():
    return community_service.chart()


@app.post("/api/community/ratings")
def api_community_rating(payload: CommunityRatingRequest):
    try:
        return community_service.save_rating(payload.song_id, payload.rater_id, payload.score)
    except CommunityValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/community/my-ratings")
def api_my_ratings(rater_id: str = Query(min_length=36, max_length=36)):
    try:
        return {"ratings": community_service.my_ratings(rater_id)}
    except CommunityValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/battle", response_class=HTMLResponse)
async def battle_page(request: Request):
    try:
        state, error = battle_service.public_state(), None
    except BattleValidationError as exc:
        state, error = None, str(exc)
    return templates.TemplateResponse(
        request=request, name="battle.html", context={"battle": state, "battle_error": error}
    )


@app.post("/api/battle/vote")
def api_battle_vote(payload: BattleVoteRequest):
    try:
        return battle_service.vote(payload.battle_id, payload.voter_id, payload.choice, payload.reason)
    except BattleValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/mentors", response_class=HTMLResponse)
async def mentors_page(request: Request, song_id: str = Query(default="", max_length=64)):
    selected_song, selection_error = _validated_selected_song(song_id)
    return templates.TemplateResponse(
        request=request,
        name="mentors.html",
        context={"selected_song": selected_song, "selection_error": selection_error},
    )


@app.post("/api/mentors/analyze")
def api_mentors_analyze(payload: SongToolRequest):
    song = songs_by_ids([payload.song_id]).get(payload.song_id)
    if not song:
        raise HTTPException(status_code=404, detail="상태 충돌이 없는 카탈로그 곡을 찾을 수 없습니다.")
    return {"song": song, "results": analyze_song(song)}


@app.get("/dance", response_class=HTMLResponse)
async def dance_page(request: Request, song_id: str = Query(default="", max_length=64)):
    selected_song, selection_error = _validated_selected_song(song_id)
    return templates.TemplateResponse(
        request=request,
        name="dance.html",
        context={"vlm_status": vlm_runtime_status(), "selected_song": selected_song, "selection_error": selection_error},
    )


@app.get("/api/dance/vlm/status")
def api_dance_vlm_status():
    return vlm_runtime_status()


@app.post("/api/dance/plan")
def api_dance_plan(payload: DanceRequest):
    song = songs_by_ids([payload.song_id]).get(payload.song_id)
    if not song:
        raise HTTPException(status_code=404, detail="상태 충돌이 없는 카탈로그 곡을 찾을 수 없습니다.")
    if payload.analysis_mode not in {"metadata", "mock_vlm", "actual_vlm"}:
        raise HTTPException(status_code=400, detail="지원하지 않는 분석 방식입니다.")
    if payload.analysis_mode == "actual_vlm":
        raise HTTPException(
            status_code=503,
            detail="실제 VLM은 아직 로드되지 않았습니다. 일반 메타데이터 또는 명시적 Mock 모드를 사용하세요.",
        )
    analysis = mock_analysis() if payload.analysis_mode == "mock_vlm" else None
    try:
        return {
            "song": song,
            "vlm_analysis": analysis,
            "plan": create_plan(song, payload.style, payload.difficulty, analysis),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/my-music", response_class=HTMLResponse)
async def my_music_page(request: Request):
    return templates.TemplateResponse(request=request, name="my_music.html", context={})


@app.get("/recommend", response_class=HTMLResponse)
async def recommendation_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="recommendation.html",
        context={
            "max_preference_length": MAX_PREFERENCE_LENGTH,
            "recommendation_status": recommendation_service.status(),
        },
    )


@app.get("/api/recommendations/status")
def api_recommendation_status():
    return recommendation_service.status()


@app.post("/api/recommendations")
async def api_recommendations(payload: RecommendationRequest):
    try:
        return await run_in_threadpool(
            recommendation_service.recommend, payload.preference, payload.limit
        )
    except RecommendationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RecommendationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/player-pilot", response_class=HTMLResponse)
async def player_pilot_page(request: Request):
    try:
        pilot = player_pilot_service.status()
        error = None
    except PlayerPilotConfigError as exc:
        pilot = {
            "active": False,
            "blockers": [str(exc)],
            "permission_status": "unverified",
        }
        error = str(exc)
    try:
        local_demo = local_audio_registry.active_demo()
        local_demo_error = None
    except LocalAudioConfigError as exc:
        local_demo = {"allowed": False, "blockers": [str(exc)]}
        local_demo_error = str(exc)
    return templates.TemplateResponse(
        request=request,
        name="player_pilot.html",
        context={
            "pilot": pilot,
            "pilot_error": error,
            "local_demo": local_demo,
            "local_demo_error": local_demo_error,
        },
    )


def _page_url(
    *, query: str, genre: str, korean_only: bool, sort: str, page: int,
    mode: str = "keyword",
) -> str:
    params: dict[str, str | int] = {"page": page, "mode": mode}
    if mode == "keyword":
        params["sort"] = sort
    if query:
        params["q"] = query
    if mode == "keyword" and genre:
        params["genre"] = genre
    if mode == "keyword" and korean_only:
        params["ko"] = "true"
    return "/?" + urlencode(params)


def _semantic_songs(hits) -> list[dict]:
    rows = songs_by_ids([hit.song_id for hit in hits])
    songs: list[dict] = []
    for hit in hits:
        song = rows.get(hit.song_id)
        if song is None:
            continue
        song["semantic_similarity"] = hit.similarity
        song["semantic_similarity_display"] = f"{hit.similarity:.3f}"
        song["semantic_rank"] = hit.rank
        songs.append(song)
    return songs


@app.get("/", response_class=HTMLResponse)
async def home(
    request: Request,
    q: str = Query(default="", max_length=MAX_QUERY_LENGTH),
    genre: str = Query(default="", max_length=100),
    ko: bool = Query(default=False),
    sort: str = Query(default="play_desc"),
    page: int = Query(default=1, ge=1, le=MAX_PAGE),
    mode: str = Query(default="keyword", max_length=16),
):
    route_started = time.perf_counter()
    search_mode = "ai" if mode == "ai" else "keyword"
    selected_sort = sort if sort in SORT_OPTIONS else "play_desc"
    ai_error: str | None = None
    ai_initialization_ms = 0.0
    ai_search_ms = 0.0
    ai_from_cache = False
    search_error: str | None = None
    db_connect_ms = 0.0
    db_query_ms = 0.0
    row_format_ms = 0.0
    search_strategy = "semantic" if search_mode == "ai" else "catalog_query"

    if search_mode == "ai":
        normalized_query = " ".join(q.strip().split())
        songs: list[dict] = []
        result_page = page
        has_previous = page > 1
        has_next = False
        elapsed_ms = 0.0
        if normalized_query:
            try:
                semantic_page = await run_in_threadpool(
                    semantic_service.search,
                    normalized_query,
                    page=page,
                    page_size=PAGE_SIZE,
                )
                songs = await run_in_threadpool(_semantic_songs, semantic_page.hits)
                result_page = semantic_page.page
                has_previous = semantic_page.has_previous
                has_next = semantic_page.has_next
                elapsed_ms = semantic_page.total_ms
                ai_initialization_ms = semantic_page.initialization_ms
                ai_search_ms = semantic_page.search_ms
                ai_from_cache = semantic_page.from_cache
            except (SemanticUnavailableError, SemanticQueryError) as exc:
                ai_error = str(exc)
        q_value = normalized_query
        genre_value = ""
        ko_value = False
    else:
        try:
            result = search_songs(
                query=q,
                genre=genre,
                korean_only=ko,
                sort=selected_sort,
                page=page,
                page_size=PAGE_SIZE,
            )
            songs = result.songs
            result_page = result.page
            has_previous = result.has_previous
            has_next = result.has_next
            elapsed_ms = result.elapsed_ms
            db_connect_ms = result.connect_ms
            db_query_ms = result.query_ms
            row_format_ms = result.format_ms
            search_strategy = result.strategy
        except (RuntimeError, sqlite3.Error) as exc:
            songs = []
            result_page = page
            has_previous = page > 1
            has_next = False
            elapsed_ms = (time.perf_counter() - route_started) * 1_000
            search_error = "로컬 음악 데이터베이스 검색에 실패했습니다. 잠시 후 다시 시도해 주세요."
        q_value = q.strip()
        genre_value = genre.strip().casefold()
        ko_value = ko

    context = {
        "q": q_value,
        "genre": genre_value,
        "ko": ko_value,
        "sort": selected_sort,
        "search_mode": search_mode,
        "is_ai_mode": search_mode == "ai",
        "sort_options": SORT_OPTIONS,
        "popular_genres": POPULAR_GENRES,
        "songs": songs,
        "page": result_page,
        "has_previous": has_previous,
        "has_next": has_next,
        "previous_url": _page_url(
            query=q_value,
            genre=genre_value,
            korean_only=ko_value,
            sort=selected_sort,
            page=max(1, result_page - 1),
            mode=search_mode,
        ),
        "next_url": _page_url(
            query=q_value,
            genre=genre_value,
            korean_only=ko_value,
            sort=selected_sort,
            page=result_page + 1,
            mode=search_mode,
        ),
        "elapsed_ms": elapsed_ms,
        "stats": catalog_stats(),
        "filters_active": bool(q_value or genre_value or ko_value),
        "ai_status": semantic_service.artifact_status(),
        "ai_error": ai_error,
        "ai_sample_size": EXPECTED_SAMPLE_SIZE,
        "ai_initialization_ms": ai_initialization_ms,
        "ai_search_ms": ai_search_ms,
        "ai_from_cache": ai_from_cache,
        "max_query_length": MAX_QUERY_LENGTH,
        "search_error": search_error,
        "search_state": (
            "failure"
            if search_error or ai_error
            else "complete"
            if songs
            else "empty"
            if bool(q_value or genre_value or ko_value)
            else "idle"
        ),
        "db_connect_ms": db_connect_ms,
        "db_query_ms": db_query_ms,
        "row_format_ms": row_format_ms,
        "search_strategy": search_strategy,
    }
    render_started = time.perf_counter()
    response = templates.TemplateResponse(
        request=request, name="index.html", context=context
    )
    render_ms = (time.perf_counter() - render_started) * 1_000
    route_ms = (time.perf_counter() - route_started) * 1_000
    response.headers["Server-Timing"] = (
        f"db-connect;dur={db_connect_ms:.2f}, "
        f"db-query;dur={db_query_ms:.2f}, "
        f"row-format;dur={row_format_ms:.2f}, "
        f"template;dur={render_ms:.2f}, route;dur={route_ms:.2f}"
    )
    return response


@app.get("/api/songs")
async def api_songs(
    q: str = Query(default="", max_length=100),
    genre: str = Query(default="", max_length=100),
    ko: bool = Query(default=False),
    sort: str = Query(default="play_desc"),
    page: int = Query(default=1, ge=1, le=MAX_PAGE),
):
    selected_sort = sort if sort in SORT_OPTIONS else "play_desc"
    result = search_songs(
        query=q, genre=genre, korean_only=ko, sort=selected_sort,
        page=page, page_size=PAGE_SIZE,
    )
    return {
        "songs": result.songs,
        "page": result.page,
        "page_size": result.page_size,
        "has_previous": result.has_previous,
        "has_next": result.has_next,
        "elapsed_ms": round(result.elapsed_ms, 2),
        "timing_ms": {
            "connect": round(result.connect_ms, 2),
            "query": round(result.query_ms, 2),
            "format": round(result.format_ms, 2),
            "total": round(result.elapsed_ms, 2),
        },
        "strategy": result.strategy,
        "filters": {
            "q": q.strip(), "genre": genre.strip(), "ko": ko,
            "sort": selected_sort,
        },
    }


@app.get("/api/semantic-search")
def api_semantic_search(
    q: str = Query(min_length=1, max_length=MAX_QUERY_LENGTH),
    page: int = Query(default=1, ge=1, le=500),
):
    try:
        result = semantic_service.search(q, page=page, page_size=PAGE_SIZE)
        songs = _semantic_songs(result.hits)
    except SemanticQueryError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SemanticUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "songs": songs,
        "query": result.query,
        "scope": "STEP 9 pilot sample",
        "sample_size": EXPECTED_SAMPLE_SIZE,
        "page": result.page,
        "page_size": result.page_size,
        "has_previous": result.has_previous,
        "has_next": result.has_next,
        "initialization_ms": round(result.initialization_ms, 3),
        "search_ms": round(result.search_ms, 3),
        "total_ms": round(result.total_ms, 3),
        "from_cache": result.from_cache,
        "similarity_notice": "코사인 유사도이며 품질 점수·정확도·확률이 아닙니다.",
    }


@app.get("/api/semantic/status")
def api_semantic_status():
    return semantic_service.artifact_status()


@app.get("/evaluate", response_class=HTMLResponse)
async def evaluation_page(request: Request, query_id: str = Query(default="", max_length=64)):
    try:
        overview = evaluation_service.overview()
        query_ids = [item["id"] for item in overview["queries"]]
        selected_id = query_id if query_id in query_ids else next(
            (item["id"] for item in overview["queries"] if not item["complete"]),
            query_ids[0],
        )
        current = evaluation_service.query_view(selected_id)
        index = query_ids.index(selected_id)
        next_id = query_ids[index + 1] if index + 1 < len(query_ids) else query_ids[0]
        previous_id = query_ids[index - 1] if index > 0 else query_ids[-1]
        metrics = evaluation_service.metrics()
        error = None
    except (EvaluationUnavailableError, EvaluationValidationError) as exc:
        overview = {"queries": [], "rated": 0, "candidate_count": 0, "complete": False}
        current = None
        next_id = previous_id = ""
        metrics = {"completed_query_comparisons": 0, "total_queries": 5, "results": []}
        error = str(exc)
    return templates.TemplateResponse(
        request=request,
        name="evaluation.html",
        context={
            "overview": overview,
            "current": current,
            "next_id": next_id,
            "previous_id": previous_id,
            "metrics": metrics,
            "evaluation_error": error,
        },
    )


@app.get("/api/evaluation/state")
def api_evaluation_state():
    try:
        return evaluation_service.overview()
    except EvaluationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/evaluation/ratings")
def api_evaluation_ratings(payload: RatingSubmission):
    try:
        return evaluation_service.save(payload.query_id, payload.judgments, payload.listening)
    except EvaluationValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EvaluationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/evaluation/metrics")
def api_evaluation_metrics():
    try:
        return evaluation_service.metrics()
    except EvaluationUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
async def health():
    stats = catalog_stats()
    status = "ok" if stats["integrity"] == "readable" else "degraded"
    return JSONResponse(
        status_code=200 if status == "ok" else 503,
        content={
            "status": status,
            "database": str(DB_PATH),
            "database_mode": "read-only immutable",
            "search_index": str(SEARCH_DB_PATH),
            "search_index_ready": SEARCH_DB_PATH.is_file(),
            "semantic_search": semantic_service.artifact_status(),
            "personalized_recommendation": recommendation_service.status(),
            **stats,
        },
    )
