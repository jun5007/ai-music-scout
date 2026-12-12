"""Two clearly unofficial, metadata-only mentor lenses for a UI pilot."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MentorEvidence(BaseModel):
    criterion: str
    matched_terms: list[str] = Field(default_factory=list)
    assessment: str
    confidence: str


class MentorResult(BaseModel):
    mentor_id: str
    display_name: str
    mode: str = "deterministic_test_fixture"
    summary: str
    evidence: list[MentorEvidence]
    limitations: list[str]
    references: list[dict[str, str]]
    reference_candidates: list[dict[str, str]]


MENTORS = {
    "bts_lens": {
        "display_name": "메시지·퍼포먼스 렌즈 (비공식 BTS 참고)",
        "criteria": {
            "message_theme": ["story", "emotion", "hope", "youth", "love", "dream", "message"],
            "performance_energy": ["dance", "anthem", "powerful", "energetic", "pop", "hip hop"],
            "contrast": ["ballad", "rap", "orchestral", "rock", "electronic"],
        },
        "references": [
            {"title": "BTS 공식 디스코그래피", "url": "https://bts.ibighit.com/eng/discography/"},
            {"title": "Proof 공식 앨범 페이지", "url": "https://bts.ibighit.com/eng/discography/detail/proof/index.html"},
        ],
        "reference_candidates": [
            {"title": "Yet To Come", "note": "공식 Proof 수록곡. 사람이 비교할 참고 후보이며 자동 유사 판정이 아닙니다."},
            {"title": "Run BTS", "note": "공식 Proof 수록곡. 사람이 비교할 참고 후보이며 자동 유사 판정이 아닙니다."}
        ],
    },
    "nmixx_lens": {
        "display_name": "전환·장르 혼합 렌즈 (비공식 NMIXX 참고)",
        "criteria": {
            "genre_mix": ["mix", "fusion", "experimental", "pop", "rock", "jazz", "hip hop"],
            "transition_potential": ["dynamic", "switch", "change", "cinematic", "dramatic"],
            "vocal_performance": ["vocal", "female vocals", "harmony", "powerful", "dance"],
        },
        "references": [
            {"title": "NMIXX 공식 디스코그래피", "url": "https://nmixx.jype.com/discography"},
            {"title": "NMIXX 공식 비디오 목록", "url": "https://nmixx.jype.com/video"},
        ],
        "reference_candidates": [
            {"title": "O.O", "note": "JYP 공식 비디오 목록 확인. 자동 유사 판정이 아닌 비교 후보입니다."},
            {"title": "DICE", "note": "JYP 공식 비디오 목록 확인. 자동 유사 판정이 아닌 비교 후보입니다."}
        ],
    },
}


def analyze_song(song: dict) -> list[dict]:
    """Return grounded test output; it never claims to have listened to the song."""
    haystack = f"{song.get('title', '')} {song.get('raw_tags', '')}".casefold()
    results: list[dict] = []
    for mentor_id, config in MENTORS.items():
        evidence = []
        total_matches = 0
        for criterion, terms in config["criteria"].items():
            matches = [term for term in terms if term.casefold() in haystack]
            total_matches += len(matches)
            evidence.append(
                MentorEvidence(
                    criterion=criterion,
                    matched_terms=matches,
                    assessment=(
                        f"제목·태그에서 {', '.join(matches)} 단서를 확인했습니다."
                        if matches
                        else "제목·태그에서 이 기준을 판단할 직접 단서를 찾지 못했습니다."
                    ),
                    confidence="metadata_evidence" if matches else "insufficient_metadata",
                )
            )
        result = MentorResult(
            mentor_id=mentor_id,
            display_name=config["display_name"],
            summary=(
                f"제목·태그에서 {total_matches}개의 기준 단서를 확인했습니다."
                if total_matches
                else "현재 메타데이터만으로는 이 관점의 판단 근거가 부족합니다."
            ),
            evidence=evidence,
            limitations=[
                "아티스트·소속사와 무관한 교육용 비공식 분석 렌즈입니다.",
                "음원을 듣지 않았고 제목·태그만 분석했습니다.",
                "실제 아티스트의 의견이나 음악 품질 평가가 아닙니다.",
            ],
            references=config["references"],
            reference_candidates=config["reference_candidates"],
        )
        results.append(result.model_dump())
    return results
