"""Metadata-derived 8-count choreography planning pilot."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.vlm_dance import VLMAnalysis


class DanceStep(BaseModel):
    count: int = Field(ge=1, le=8)
    move_id: str
    move_name: str
    instruction: str
    safety_note: str
    animation_state: str


class DancePlan(BaseModel):
    style: str
    song_id: str
    source: str = "title_and_tags_only"
    beat_synchronized: bool = False
    difficulty: str = "easy"
    analysis_mode: str = "metadata_only"
    vlm_evidence: dict | None = None
    steps: list[DanceStep] = Field(min_length=8, max_length=8)
    limitations: list[str]


MOVE_LIBRARY = {
    "easy": [
        ("step_touch", "스텝 터치", "오른쪽으로 한 걸음 이동하고 왼발을 가볍게 모읍니다."),
        ("step_touch_left", "반대 스텝 터치", "왼쪽으로 한 걸음 이동하고 오른발을 가볍게 모읍니다."),
        ("arm_wave", "작은 팔 웨이브", "팔을 어깨 높이 아래에서 부드럽게 이어 움직입니다."),
        ("clap", "클랩", "가슴 앞에서 무리 없이 한 번 박수칩니다."),
    ],
    "kpop": [
        ("point_right", "라이트 포인트", "오른쪽으로 체중을 옮기며 손끝을 가볍게 뻗습니다."),
        ("point_left", "레프트 포인트", "왼쪽으로 체중을 옮기며 반대 손을 뻗습니다."),
        ("body_line", "바디 라인", "상체를 곧게 세우고 양팔로 선을 만듭니다."),
        ("pose", "엔딩 포즈", "균형을 유지할 수 있는 작은 포즈로 멈춥니다."),
    ],
    "hiphop": [
        ("bounce", "바운스", "무릎을 살짝 굽혀 낮은 강도로 리듬을 표시합니다."),
        ("side_groove", "사이드 그루브", "좌우로 천천히 체중을 이동합니다."),
        ("chest_point", "체스트 포인트", "가슴을 과하게 꺾지 않고 작은 악센트를 줍니다."),
        ("freeze", "프리즈", "발을 어깨너비로 두고 안정적으로 멈춥니다."),
    ],
}


def create_plan(
    song: dict,
    style: str,
    difficulty: str = "easy",
    analysis: dict | None = None,
) -> dict:
    if style not in MOVE_LIBRARY:
        raise ValueError("지원 스타일은 easy, kpop, hiphop입니다.")
    if difficulty not in {"easy", "medium"}:
        raise ValueError("현재 안전 파일럿 난이도는 easy 또는 medium입니다.")
    parsed_analysis = VLMAnalysis.model_validate(analysis) if analysis else None
    moves = MOVE_LIBRARY[style]
    if parsed_analysis and parsed_analysis.movement_direction in {"left", "rotation"}:
        moves = moves[1:] + moves[:1]
    steps = []
    for index in range(8):
        move_id, move_name, instruction = moves[index % len(moves)]
        steps.append(
            DanceStep(
                count=index + 1,
                move_id=move_id,
                move_name=move_name,
                instruction=instruction,
                safety_note="통증이나 어지러움이 있으면 즉시 중단하세요.",
                animation_state=move_id,
            )
        )
    return DancePlan(
        style=style,
        song_id=song["song_id"],
        difficulty=difficulty,
        source=("mock_vlm_plus_metadata" if parsed_analysis and parsed_analysis.analysis_mode == "mock_vlm" else "title_and_tags_only"),
        analysis_mode=(parsed_analysis.analysis_mode if parsed_analysis else "metadata_only"),
        vlm_evidence=(
            {
                "video_id": parsed_analysis.video_id,
                "movement_description": parsed_analysis.movement_description,
                "body_parts": parsed_analysis.body_parts,
                "movement_direction": parsed_analysis.movement_direction,
                "evidence_type": parsed_analysis.evidence_type,
            }
            if parsed_analysis else None
        ),
        steps=steps,
        limitations=[
            "제목·태그, 선택 스타일과 선택적으로 검증된 VLM 스키마를 이용한 규칙 기반 초안입니다.",
            "오디오 비트·BPM·가사를 분석하지 않아 음악과 동기화됐다고 볼 수 없습니다.",
            "원본 영상 안무를 복제하지 않고 제한된 기본 동작 라이브러리만 조합합니다.",
            "전문 안무 또는 신체 안전 지도가 아닙니다.",
        ],
    ).model_dump()


def build_choreography_prompt(song: dict, style: str, difficulty: str, analysis: dict) -> str:
    """Prepare a future LLM prompt without running or downloading a model."""
    parsed = VLMAnalysis.model_validate(analysis)
    tags = ", ".join(song.get("tags") or [])
    return (
        "다음 메타데이터와 영상 분석 요약을 참고해 안전한 8카운트 안무 JSON을 작성하세요. "
        "원본 영상의 안무를 그대로 복제하지 말고 기본 동작을 새로 조합하세요. "
        "음악 비트를 분석했다고 주장하지 마세요.\n"
        f"곡 제목: {song.get('title', '')}\n태그: {tags}\n스타일: {style}\n난이도: {difficulty}\n"
        f"영상 동작 요약: {parsed.movement_description}\n"
        f"신체 부위: {', '.join(parsed.body_parts)}\n방향: {parsed.movement_direction}\n"
        "출력: count 1~8, move_id, move_name, instruction, safety_note, animation_state"
    )
