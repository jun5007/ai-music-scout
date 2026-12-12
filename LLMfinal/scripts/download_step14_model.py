"""Resumable multi-connection downloader for the one approved STEP 14 model.

The repository, revision, filename, expected size, and SHA-256 are pinned. No
other model can be selected through command-line input.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import get_hf_file_metadata, hf_hub_url


ROOT = Path(__file__).resolve().parents[1]
REPO = "Qwen/Qwen3-4B-GGUF"
REVISION = "bc640142c66e1fdd12af0bd68f40445458f3869b"
FILENAME = "Qwen3-4B-Q4_K_M.gguf"
EXPECTED_SIZE = 2_497_280_256
EXPECTED_SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
TARGET = ROOT / "data" / "models" / "qwen3-4b" / FILENAME
STATE = TARGET.with_suffix(TARGET.suffix + ".ranges.json")
MANIFEST = TARGET.parent / "model_manifest.json"
WORKERS = max(2, min(12, int(os.environ.get("AI_MUSIC_SCOUT_DOWNLOAD_WORKERS", "8"))))
CONNECTIONS = max(1, min(WORKERS, int(os.environ.get("AI_MUSIC_SCOUT_DOWNLOAD_CONNECTIONS", "2"))))
CHUNK = 1024 * 1024
state_lock = threading.Lock()
stop_event = threading.Event()


def save_state(progress: list[int], ranges: list[tuple[int, int]]) -> None:
    payload = {
        "repo": REPO, "revision": REVISION, "filename": FILENAME,
        "expected_size": EXPECTED_SIZE, "expected_sha256": EXPECTED_SHA256,
        "ranges": [{"start": start, "end": end, "next": progress[i]} for i, (start, end) in enumerate(ranges)],
    }
    temporary = STATE.with_suffix(STATE.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(STATE)


def load_progress(ranges: list[tuple[int, int]]) -> list[int]:
    if not STATE.is_file():
        return [start for start, _ in ranges]
    try:
        data = json.loads(STATE.read_text(encoding="utf-8"))
        if data.get("expected_sha256") != EXPECTED_SHA256 or data.get("expected_size") != EXPECTED_SIZE:
            raise ValueError("state mismatch")
        saved = data["ranges"]
        if [(item["start"], item["end"]) for item in saved] != ranges:
            raise ValueError("range mismatch")
        return [max(start, min(int(item["next"]), end + 1)) for item, (start, end) in zip(saved, ranges)]
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"이어받기 상태 파일을 검증할 수 없습니다: {STATE}") from exc


def worker(index: int, url: str, bounds: tuple[int, int], progress: list[int], ranges: list[tuple[int, int]]) -> None:
    _, end = bounds
    attempts = 0
    while progress[index] <= end and not stop_event.is_set():
        current = progress[index]
        try:
            with requests.get(url, headers={"Range": f"bytes={current}-{end}"}, stream=True, timeout=(20, 90)) as response:
                if response.status_code != 206:
                    raise RuntimeError(f"Range 응답이 206이 아닙니다: {response.status_code}")
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {current}-"):
                    raise RuntimeError("서버의 Content-Range가 요청과 다릅니다.")
                with TARGET.open("r+b", buffering=0) as output:
                    output.seek(current)
                    checkpoint = current
                    for chunk in response.iter_content(chunk_size=CHUNK):
                        if stop_event.is_set():
                            return
                        if not chunk:
                            continue
                        remaining = end - progress[index] + 1
                        block = chunk[:remaining]
                        output.write(block)
                        progress[index] += len(block)
                        if progress[index] - checkpoint >= 8 * CHUNK:
                            with state_lock:
                                save_state(progress, ranges)
                            checkpoint = progress[index]
                attempts = 0
        except (OSError, requests.RequestException, RuntimeError) as exc:
            attempts += 1
            if attempts > 20:
                stop_event.set()
                raise RuntimeError(f"구간 {index} 다운로드가 반복 실패했습니다: {exc}") from exc
            time.sleep(min(30, attempts * 2))
        finally:
            with state_lock:
                save_state(progress, ranges)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    metadata = get_hf_file_metadata(hf_hub_url(REPO, FILENAME, revision=REVISION))
    if metadata.size != EXPECTED_SIZE or metadata.etag != EXPECTED_SHA256:
        raise SystemExit("공식 저장소 파일의 크기 또는 SHA-256이 고정값과 달라 중단합니다.")
    segment = (EXPECTED_SIZE + WORKERS - 1) // WORKERS
    ranges = [(start, min(EXPECTED_SIZE - 1, start + segment - 1)) for start in range(0, EXPECTED_SIZE, segment)]
    progress = load_progress(ranges)
    if not TARGET.exists():
        with TARGET.open("wb") as output:
            output.truncate(EXPECTED_SIZE)
        save_state(progress, ranges)
    elif TARGET.stat().st_size != EXPECTED_SIZE:
        raise SystemExit("대상 파일 크기가 고정 크기와 다릅니다. 자동으로 덮어쓰지 않습니다.")
    initial = sum(next_byte - start for next_byte, (start, _) in zip(progress, ranges))
    print(f"공식 Qwen3-4B Q4_K_M · {WORKERS}개 구간/{CONNECTIONS}개 동시 연결 · 이어받기 {initial / 2**20:.1f} MiB")
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=CONNECTIONS) as executor:
        futures = [executor.submit(worker, i, metadata.location, bounds, progress, ranges) for i, bounds in enumerate(ranges)]
        while not all(future.done() for future in futures):
            downloaded = sum(next_byte - start for next_byte, (start, _) in zip(progress, ranges))
            elapsed = max(.001, time.perf_counter() - started)
            print(f"진행 {downloaded / EXPECTED_SIZE * 100:5.1f}% · {downloaded / 2**20:.1f} MiB · {(downloaded - initial) / elapsed / 2**20:.2f} MiB/s", flush=True)
            time.sleep(10)
        for future in futures:
            future.result()
    digest = sha256_file(TARGET)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"SHA-256 불일치: {digest}")
    STATE.unlink(missing_ok=True)
    MANIFEST.write_text(json.dumps({
        "repo": REPO, "revision": REVISION, "filename": FILENAME,
        "size": EXPECTED_SIZE, "sha256": digest, "verified": True,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"완료: {TARGET}\nSHA-256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
