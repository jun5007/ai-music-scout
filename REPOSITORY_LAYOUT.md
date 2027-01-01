# 실행 경로 및 보존 구조 / Repository entry points

**공개 실행 기준은 저장소 루트입니다.** LLMfinal is the historical original-project snapshot, not the current public-demo entry point.

| 목적 / Purpose | 경로 / Canonical path |
|---|---|
| 합성 데이터 / Synthetic fixture | [scripts/create_demo_fixture.py](scripts/create_demo_fixture.py) |
| 로컬 데모 실행 / Run | [scripts/run_demo.py](scripts/run_demo.py) |
| 웹 구현 / Public web source | [app](app/) |
| 공개 테스트 / Public checks | [tests/test_public_demo.py](tests/test_public_demo.py), [tests/test_public_catalog.py](tests/test_public_catalog.py) |
| 과거 실험 근거 / Historical evidence | [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md) |
| 개발 시점 기록 / Preserved snapshot | [LLMfinal](LLMfinal/) |

Main snapshot before this PR, 2027-01-01: 110 root/LLMfinal same-relative-path pairs, 106 identical blob IDs and four different. The public search-index fallback change is applied to root app/database.py only; the historical copy is preserved. Git already deduplicates identical blobs; do not remove or sync these directories indiscriminately. No private catalog, songs, weights or embeddings are added by this change.

중복 경로는 보존하고 현재 실행 기준만 명확히 합니다. 원본 규모 실험, 실제 추천 품질과 GPU의 재검증은 별도입니다.
