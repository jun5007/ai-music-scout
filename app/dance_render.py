"""Small, deterministic 9:16 preview renderer interface (no audio)."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "dance_pilot" / "previews"


class RenderError(RuntimeError):
    pass


class RenderSpec(BaseModel):
    width: int = Field(default=360, ge=180, le=1080)
    height: int = Field(default=640, ge=320, le=1920)
    fps: int = Field(default=12, ge=6, le=30)
    duration_seconds: float = Field(default=2.0, gt=0, le=60)
    format: str = "mp4"
    include_audio: bool = False
    aspect_ratio: str = "9:16"


def timeline_for_plan(plan: dict, duration_seconds: float = 8.0) -> list[dict]:
    steps = plan.get("steps") or []
    if len(steps) != 8:
        raise RenderError("렌더링 계획에는 정확히 8개 카운트가 필요합니다.")
    seconds_per_count = duration_seconds / 8
    return [
        {
            "count": step["count"],
            "animation_state": step["animation_state"],
            "start_seconds": round(index * seconds_per_count, 4),
            "end_seconds": round((index + 1) * seconds_per_count, 4),
        }
        for index, step in enumerate(steps)
    ]


def _set_pixel(buffer: bytearray, width: int, height: int, x: int, y: int, color: tuple[int, int, int]):
    if 0 <= x < width and 0 <= y < height:
        offset = (y * width + x) * 3
        buffer[offset:offset + 3] = bytes(color)


def _line(buffer: bytearray, width: int, height: int, x0: int, y0: int, x1: int, y1: int, color):
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    error = dx + dy
    while True:
        for px in range(-2, 3):
            for py in range(-2, 3):
                _set_pixel(buffer, width, height, x0 + px, y0 + py, color)
        if x0 == x1 and y0 == y1:
            break
        twice = 2 * error
        if twice >= dy:
            error += dy
            x0 += sx
        if twice <= dx:
            error += dx
            y0 += sy


def _frame(width: int, height: int, phase: float) -> bytes:
    background = bytes((13, 16, 24))
    buffer = bytearray(background * (width * height))
    center_x = int(width / 2 + math.sin(phase * math.tau) * width * 0.12)
    head_y, shoulder_y, hip_y, foot_y = int(height * .25), int(height * .35), int(height * .55), int(height * .78)
    color = (201, 191, 255)
    radius = max(8, width // 24)
    for y in range(head_y - radius, head_y + radius + 1):
        for x in range(center_x - radius, center_x + radius + 1):
            if (x - center_x) ** 2 + (y - head_y) ** 2 <= radius ** 2:
                _set_pixel(buffer, width, height, x, y, color)
    _line(buffer, width, height, center_x, head_y + radius, center_x, hip_y, color)
    arm_offset = int(math.sin(phase * math.tau) * height * .08)
    _line(buffer, width, height, center_x, shoulder_y, center_x - width // 6, shoulder_y - arm_offset, color)
    _line(buffer, width, height, center_x, shoulder_y, center_x + width // 6, shoulder_y + arm_offset, color)
    _line(buffer, width, height, center_x, hip_y, center_x - width // 10, foot_y, color)
    _line(buffer, width, height, center_x, hip_y, center_x + width // 10, foot_y, color)
    return bytes(buffer)


def render_test_preview(
    output_name: str = "step17_mock_choreography.mp4",
    spec: RenderSpec | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> dict:
    """Render a tiny project-owned silent MP4 to validate the interface only."""
    spec = spec or RenderSpec()
    if Path(output_name).name != output_name or not output_name.casefold().endswith(".mp4"):
        raise RenderError("출력 파일명은 폴더 없는 MP4 이름이어야 합니다.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RenderError("ffmpeg가 설치되어 있지 않습니다.")
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / output_name
    frame_count = int(spec.duration_seconds * spec.fps)
    with tempfile.TemporaryDirectory(prefix="dance_render_") as directory:
        raw_path = Path(directory) / "frames.rgb"
        with raw_path.open("wb") as handle:
            for index in range(frame_count):
                handle.write(_frame(spec.width, spec.height, index / max(1, frame_count - 1)))
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{spec.width}x{spec.height}",
            "-framerate", str(spec.fps), "-i", str(raw_path), "-an", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        if result.returncode != 0:
            raise RenderError("테스트 MP4 렌더링에 실패했습니다.")
    return {
        "status": "rendered_test_preview",
        "path": str(output),
        "bytes": output.stat().st_size,
        "spec": spec.model_dump(),
        "notice": "프로젝트 자체 제작 무음 스틱 피겨 테스트이며 실제 VLM·LLM 안무 결과가 아닙니다.",
    }
