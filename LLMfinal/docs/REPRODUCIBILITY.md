# 재현성과 공개 경계

## 합성 demo

```bash
python -m pip install -r requirements.txt
python scripts/create_demo_fixture.py
python scripts/run_demo.py
python -m pytest tests/test_public_demo.py -q
```

합성 fixture는 고정 UUID namespace와 순서로 생성됩니다. 외부 네트워크와 난수를 사용하지 않습니다.

## 실제 실험 환경

- Python 3.13
- `intfloat/multilingual-e5-small`, 고정 revision 기록
- 5,000곡, 384차원 float32 파일럿
- Qwen3-4B Q4_K_M + llama.cpp 로컬 endpoint
- FastAPI/Uvicorn/Jinja2

모델 가중치·SQLite·표본·임베딩은 저장소에 없습니다. README의 기존 수치는 원본 manifest와 보고서에 근거하지만 clean clone에서 모델 성능을 재측정한 값이 아닙니다.

## 공개 전 남은 검증

1. 저장소 라이선스 선택
2. 합성 demo UI 스크린샷 촬영·육안 검토
3. 새 환경 clean install
4. 공개 export 비밀·절대경로·대용량 파일 재검사
5. 원격 저장소 생성·Push 별도 승인

