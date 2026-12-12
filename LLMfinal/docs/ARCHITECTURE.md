# 아키텍처

## 책임 분리

| 계층 | 역할 | 하지 않는 일 |
|---|---|---|
| Qwen3 | 자연어 취향 구조화, 제한된 설명 초안 | 최종 곡 ID·순위 결정 |
| E5 | 제목·태그의 의미적 유사 후보 검색 | 음원·가사 분석 |
| Python | ID·태그·제외 조건 검증, 점수·다양성 재순위화 | 확인되지 않은 취향 사실 생성 |
| SQLite | 실제 카탈로그와 검색 가능한 메타데이터 | 공개 권한 보증 |
| FastAPI | API, fallback, UI 상태 전달 | 모델 실패를 성공으로 위장 |

## 추천 흐름

```text
Preference text
  ├─ local Qwen3 endpoint unavailable → deterministic parser/fallback
  └─ Qwen3 TasteProfile JSON
       → validate profile against the original request
       → E5 retrieval over title + tags
       → resolve every candidate against SQLite
       → remove explicit conflicts
       → deterministic score + creator diversity
       → grounded explanation or safe metadata fallback
```

각 추천에는 설명 출처와 fallback 상태가 포함됩니다. 모델 출력이 JSON·ID·근거 계약을 통과하지 못하면 폐기합니다.

## 공개 demo

`scripts/create_demo_fixture.py`는 외부 데이터와 무관한 합성 SQLite 60곡과 FTS5 검색 인덱스를 생성합니다. 실제 모델을 실행하지 않으며 핵심 UI·읽기 전용 검색 경로를 확인하는 용도입니다.

