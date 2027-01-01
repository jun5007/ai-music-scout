**한국어** | [English](README_EN.md)

# 근거 검증형 음악 추천 실험 | AI Music Scout

[Portfolio / 포트폴리오](https://jun5007.github.io/ko/) · [GitHub profile](https://github.com/jun5007)

**Quick links / 빠른 탐색:** [결론](#현재-결론) · [실제 결과](#실제-측정-결과) · [데모](#공개-합성-demo-실행) · [한계](#알려진-한계)

자연어 취향을 음악 메타데이터 검색과 추천 조건으로 연결해 본 개인 프로토타입입니다. **연구 프로토타입**이며, 사람 대상 추천 품질이나 전체 규모 성능이 입증된 서비스로 소개하지 않습니다.

> 이 저장소는 공개 포트폴리오용 export입니다. 실제 데이터, 모델 가중치, 음원, 임베딩, 사용자 평가와 학교 서버 설정은 포함하지 않습니다. 프로젝트 소스는 MIT License로 공개합니다.

## 현재 결론

카탈로그 구축, 5,000곡 의미 검색 파일럿, Python의 곡 ID·제외 조건·근거 검증, FastAPI UI와 합성 60곡 데모까지 진행했습니다. 그러나 추천 결과에 대한 사람 평가, 전체 카탈로그 임베딩, 변경 후 실제 GPU 반복 검증과 공개 배포는 완료하지 못했습니다. 이 저장소는 완성 서비스의 성과보다 **구현 과정, 실패한 가정, 남은 검증 과제**를 보여주는 기록입니다.

## 해결하려는 문제

일반 키워드 검색은 “비 오는 밤에 듣는 잔잔한 피아노”처럼 상황·분위기·악기가 섞인 한국어 취향을 놓치기 쉽습니다. 반대로 LLM에 곡 선택과 설명을 모두 맡기면 존재하지 않는 곡 ID나 근거를 만들 수 있습니다.

AI Music Scout는 역할을 분리합니다.

```mermaid
flowchart LR
  A["자연어 취향"] --> B["Qwen3<br/>선호·제외 조건 구조화"]
  A -.->|모델이 없을 때| R["규칙 기반 해석"]
  B --> C["multilingual-E5<br/>제목·태그 후보 검색"]
  C --> D["Python<br/>곡 ID 검증·제외 조건·재순위화"]
  R --> D
  S["SQLite 카탈로그"] --> D
  D --> E["근거 설명<br/>Qwen3 또는 안전 fallback"]
  E --> F["FastAPI 웹 UI"]
```

LLM과 임베딩 모델은 후보 이해와 표현을 돕지만, 최종 곡 ID·순위·충돌 조건은 Python이 검증합니다.

## 구현 범위

- 414,737곡 메타데이터 카탈로그 구축 파이프라인
- 상태 충돌 708곡을 제외한 414,029곡 일반 검색 설계
- `multilingual-e5-small` 5,000곡·384차원 의미 검색 파일럿
- Qwen3-4B 취향 JSON 구조화와 근거 설명
- 비선호 조건, 실제 ID, 태그 근거, 설명 출처 검증
- FastAPI/Jinja2 검색·추천 UI와 반응형 내비게이션
- rules/mock/실제 모델 결과를 구분하는 fallback 구조
- 전체 원본 프로젝트 자동 테스트 161개

차트, 블라인드 배틀, AI 멘토, Dance Studio와 VLM 입력 계약은 파일럿입니다. 실제 음질·가창·오디오 분석이나 VLM 영상 추론을 완료했다고 주장하지 않습니다.

## 실제 측정 결과 (원본 실험 기록)

| 항목 | 조건 | 관찰 결과 | 제한 |
|---|---|---:|---|
| E5 임베딩 | 5,000곡, 384차원, Windows CPU | 326.476초, 15.315곡/초 | 단일 실행 |
| 검색 비교 | 동일 5,000곡, 30질의 | 키워드 73.903ms / E5 128.032ms 중앙값 | 사람 정확도 없음 |
| GPU 추천 | Qwen3-4B + E5 + FastAPI | 3개 취향 시나리오, 18곡 | 통제 반복 실험 아님 |
| 규칙 검증 | STEP 26 | 필수 8/8, 세부 34/34, 순위 정책 5/5 | 실제 GPU 개선 재검증 전 |
| 회귀 테스트 | 원본 로컬 프로젝트 | 161 PASS | 공개 demo와 데이터 범위가 다름 |

위 수치는 기존 프로젝트 실험 기록이며 이 export 생성 시 새로 측정한 모델 성능이 아닙니다.

## 공개 합성 demo 실행

Python 3.13 기준입니다. 먼저 이 저장소의 루트에서 실행합니다.

Windows PowerShell:

```powershell
python --version  # Python 3.13 확인
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/create_demo_fixture.py
python scripts/run_demo.py
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/create_demo_fixture.py
python scripts/run_demo.py
```

브라우저에서 `http://127.0.0.1:8000`을 엽니다. demo는 합성 곡 60개만 사용하고 외부 음악이나 모델을 다운로드하지 않습니다. 의미 검색과 Qwen3는 별도 데이터·모델이 없으면 비활성 또는 안전 fallback 상태입니다. 실행 중 생성되는 `data/demo/*.sqlite`는 로컬 생성물이며 `.gitignore`에 의해 Git에서 제외됩니다.

공개 demo smoke test:

```bash
python -m pytest tests/test_public_demo.py -q
```

[공개 데모 CI](https://github.com/jun5007/ai-music-scout/actions/runs/52058827103)는 smoke test 1개를 통과했습니다. 원본 161개 테스트 중 일부는 비공개 414,737곡 카탈로그와 5,000곡 임베딩을 요구하므로 clean export에서 그대로 실행할 수 없습니다. 이를 demo 테스트 성공으로 대체해 전체 원본 테스트가 재현됐다고 주장하지 않습니다.

## 실제 데이터·모델을 연결하는 방법

- 카탈로그: `AI_MUSIC_SCOUT_DB`
- 검색 인덱스: `AI_MUSIC_SCOUT_SEARCH_DB`
- 의미 검색 산출물: `AI_MUSIC_SCOUT_SEMANTIC_DIR`
- 로컬 LLM endpoint: `AI_MUSIC_SCOUT_LLM_BASE_URL`

실제 값은 `.env`나 프로세스 환경변수로만 설정합니다. DB, 임베딩, GGUF와 모델 cache는 Git에 추가하지 않습니다.

## 기여와 AI 활용

개인 프로젝트입니다. 개발에 AI 코딩 도구 Codex를 사용했습니다. 공개 저장소의 설치 오류 수정과 문서 정리에는 Claude를 사용했습니다.

## 데이터와 라이선스 경계

- 외부 음악 메타데이터와 파생 DB는 재배포하지 않습니다.
- 음원·가사·외부 URL은 demo에 포함하지 않습니다.
- 모든 원본 카탈로그 곡의 사용 권한은 `unverified`였으며 URL 존재는 재사용 허가가 아닙니다.
- `intfloat/multilingual-e5-small`: 모델 카드 기준 MIT.
- Qwen3-4B GGUF: 가중치 미포함. 공식 모델 저장소와 라이선스를 별도 확인해야 합니다.
- 이 프로젝트에서 작성한 소스는 저장소의 [MIT License](LICENSE)를 따릅니다. 외부 모델·도구·데이터에는 각 원 저작자의 라이선스가 별도로 적용됩니다.

## 문서

- [아키텍처](docs/ARCHITECTURE.md)
- [실험 결과](docs/EXPERIMENT_RESULTS.md)
- [현재 상태](docs/PROJECT_STATUS.md)
- [회고](docs/PROJECT_RETROSPECTIVE.md)
- [재현과 공개 경계](docs/REPRODUCIBILITY.md)

## 알려진 한계

- 사람 관련도 라벨이 없어 Precision@5·nDCG@5는 미측정입니다.
- 전체 414,737곡 임베딩은 생성하지 않았습니다.
- 실제 음악을 재생·분석하거나 음질을 평가하지 않았습니다.
- STEP 26 변경 후 실제 GPU 모델 품질 재검증이 남아 있습니다.
- 사용자 인증과 프로덕션 서비스 배포는 구현하지 않았습니다.
- 공개용 합성 demo는 실제 프로젝트 데이터 규모나 모델 품질을 재현하지 않습니다.

## 스크린샷 상태

![합성 60곡 데모의 검색 화면](docs/assets/synthetic-demo-search.png)

합성 곡 60개로 실행한 화면입니다. 기존 UI 스크린샷은 제3자 곡 메타데이터와 학교 표기가 있어 공개하지 않습니다.


### 공개 카탈로그 회귀 검사

`python -m unittest discover -s tests -p test_public_catalog.py -v`로 합성 카탈로그 회귀 검사 8개를 실행할 수 있습니다. 2027-01-01 로컬 검사에서 기존 코드의 검색 인덱스 누락 시 장르 검색 오류 2건을 확인했고, 카탈로그의 정규화 태그 표로 대체하는 수정 후 8개 모두 통과했습니다. CI는 기존 웹 smoke test와 새 검사들을 실행하도록 구성합니다. 실제 추천 품질, 전체 원본 데이터 및 GPU 검증과는 별개입니다. 실행 가능한 루트 `app/`을 수정했으며 `LLMfinal/`은 당시 기록으로 보존합니다.

[실행 경로 및 보존 구조 / Repository layout](REPOSITORY_LAYOUT.md)

## 공개 합성 추천 순위 파일럿 (2027-01-01)
동일 ID가 반복 후보에 들어오면 중복 추천할 수 있고 NaN·무한대 점수가 순위를 왜곡할 수 있는 부분을 수정했다. 실제 음원·임베딩 없이 합성 카탈로그 60개, 사전 정의 태그 질의 6개를 사용해 동일 유사도(모두 0.5)에서 메타데이터 재순위화 효과를 분리했다. 기준선은 기존 카탈로그 순서 상위 5개, 관련성은 해당 합성 태그의 포함 여부로 정했다.
| 방법 | Precision@5 | Recall@5 | nDCG@5 | 제외 태그 위반 합계 |
|---|---:|---:|---:|---:|
| 카탈로그 순서 기준선 | 0.167 | 0.083 | 0.167 | 3 |
| 규칙 재순위화 | 0.400 | 0.200 | 0.553 | 0 |
`python scripts/evaluate_public_ranking.py`로 재현하며 신규 테스트 5개를 통과했다. 기존 8개 카탈로그 테스트는 그대로 유지한다. 이 결과는 설계된 합성 태그 조건에서의 규칙 동작이며 실제 E5/Qwen 모델 성능, 전체 카탈로그 성능 또는 사용자 취향 만족도가 아니다.
