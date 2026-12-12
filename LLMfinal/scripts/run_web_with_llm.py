"""Start the pinned local llama-server and AI Music Scout web app.

Windows and Ubuntu paths are configurable with environment variables. This script
never downloads models or contacts a remote AI API.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get(
    "AI_MUSIC_SCOUT_LLM_MODEL_PATH",
    ROOT / "data" / "models" / "qwen3-4b" / "Qwen3-4B-Q4_K_M.gguf",
)).expanduser().resolve()
DEFAULT_BINARY = (
    ROOT / "tools" / "llama.cpp" / "llama-server.exe"
    if platform.system() == "Windows"
    else ROOT / "tools" / "llama.cpp" / "llama-server"
)
BINARY = Path(os.environ.get("AI_MUSIC_SCOUT_LLM_SERVER_BIN", DEFAULT_BINARY)).expanduser().resolve()
LLM_HOST = "127.0.0.1"
LLM_PORT = int(os.environ.get("AI_MUSIC_SCOUT_LLM_PORT", "8081"))
WEB_PORT = int(os.environ.get("AI_MUSIC_SCOUT_WEB_PORT", "8000"))
THREADS = int(os.environ.get("AI_MUSIC_SCOUT_LLM_THREADS", str(max(1, (os.cpu_count() or 4) // 2))))
CONTEXT = int(os.environ.get("AI_MUSIC_SCOUT_LLM_CONTEXT", "4096"))
STATE_DIR = ROOT / "data" / "processed" / "recommendation"
MODEL_MANIFEST = MODEL.parent / "model_manifest.json"
EXPECTED_MODEL_SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"


def health_ready() -> bool:
    try:
        with urllib.request.urlopen(f"http://{LLM_HOST}:{LLM_PORT}/health", timeout=1.0) as response:
            return response.status == 200
    except OSError:
        return False


def port_open() -> bool:
    try:
        with socket.create_connection((LLM_HOST, LLM_PORT), timeout=0.5):
            return True
    except OSError:
        return False


def start_web() -> int:
    print(f"브라우저 주소: http://127.0.0.1:{WEB_PORT}/recommend")
    web = subprocess.Popen([
        sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
        "--port", str(WEB_PORT),
    ], cwd=ROOT, env=os.environ.copy())
    return web.wait()


def main() -> int:
    os.environ["AI_MUSIC_SCOUT_LLM_BASE_URL"] = f"http://{LLM_HOST}:{LLM_PORT}"
    if health_ready():
        print(f"[확인] 기존 localhost LLM 서버를 재사용합니다: {LLM_HOST}:{LLM_PORT}")
        print("[주의] 실제 모델 ID는 /v1/models 응답과 서버 manifest로 별도 확인해야 합니다.")
        return start_web()
    if port_open():
        print(
            f"[오류] {LLM_HOST}:{LLM_PORT} 포트가 사용 중이지만 LLM health 확인에 실패했습니다. "
            "기존 프로세스를 종료하거나 새 서버를 시작하지 않습니다.",
            file=sys.stderr,
        )
        return 4
    if not MODEL.is_file():
        print(f"[오류] 고정된 GGUF 모델이 없습니다: {MODEL}", file=sys.stderr)
        return 2
    try:
        manifest = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print("[오류] SHA-256 검증 완료 manifest가 없습니다. 모델 다운로드를 먼저 완료하세요.", file=sys.stderr)
        return 2
    if not manifest.get("verified") or manifest.get("sha256") != EXPECTED_MODEL_SHA256:
        print("[오류] 모델 검증 manifest가 고정 SHA-256과 일치하지 않습니다.", file=sys.stderr)
        return 2
    if not BINARY.is_file():
        print(f"[오류] llama-server 실행 파일이 없습니다: {BINARY}", file=sys.stderr)
        return 2
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        str(BINARY), "--model", str(MODEL), "--host", LLM_HOST, "--port", str(LLM_PORT),
        "--ctx-size", str(CONTEXT), "--threads", str(THREADS), "--parallel", "1", "--jinja",
    ]
    print("[1/2] 로컬 Qwen3 서버를 시작합니다. 첫 로딩에는 시간이 걸릴 수 있습니다.")
    started = time.perf_counter()
    llm = subprocess.Popen(command, cwd=ROOT)
    (STATE_DIR / "llama_server.pid").write_text(str(llm.pid), encoding="ascii")
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if llm.poll() is not None:
                print(f"[오류] llama-server가 종료되었습니다(코드 {llm.returncode}).", file=sys.stderr)
                return 3
            if health_ready():
                break
            time.sleep(1)
        else:
            print("[오류] 10분 안에 LLM 서버가 준비되지 않았습니다.", file=sys.stderr)
            return 3
        load_seconds = time.perf_counter() - started
        (STATE_DIR / "runtime_metadata.json").write_text(json.dumps({
            "model_path": str(MODEL), "server_binary": str(BINARY), "server_pid": llm.pid,
            "model_load_seconds": round(load_seconds, 3), "threads": THREADS,
            "context_size": CONTEXT, "platform": platform.platform(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[2/2] LLM 준비 완료: {load_seconds:.1f}초")
        return start_web()
    except KeyboardInterrupt:
        return 0
    finally:
        if llm.poll() is None:
            llm.terminate()
            try:
                llm.wait(timeout=10)
            except subprocess.TimeoutExpired:
                llm.kill()


if __name__ == "__main__":
    raise SystemExit(main())
