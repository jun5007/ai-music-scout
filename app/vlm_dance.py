"""Safe local video preparation and schema validation for a future dance VLM.

No URL downloader and no implicit model download are provided by design.
"""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = PROJECT_ROOT / "data" / "processed" / "dance_pilot" / "inputs"
DEFAULT_TEMP_ROOT = PROJECT_ROOT / "data" / "processed" / "dance_pilot" / "tmp"
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm"}
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_DURATION_SECONDS = 60.0
MAX_FRAME_COUNT = 7_200
MAX_DIMENSION = 3_840
MAX_EXTRACTED_FRAMES = 12


class DanceVideoError(ValueError):
    pass


class VideoMetadata(BaseModel):
    video_id: str
    path: str
    extension: str
    size_bytes: int = Field(gt=0, le=MAX_VIDEO_BYTES)
    duration_seconds: float = Field(gt=0, le=MAX_DURATION_SECONDS)
    frame_count: int = Field(gt=0, le=MAX_FRAME_COUNT)
    width: int = Field(gt=0, le=MAX_DIMENSION)
    height: int = Field(gt=0, le=MAX_DIMENSION)
    fps: float = Field(gt=0, le=240)
    permission_status: Literal["project_owned", "dataset_terms_confirmed"]


class FrameSample(BaseModel):
    index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0)
    path: str


class VLMAnalysis(BaseModel):
    video_id: str = Field(min_length=1, max_length=160)
    source_dataset: str = Field(min_length=1, max_length=100)
    source_start_time: float = Field(ge=0)
    source_end_time: float = Field(gt=0)
    movement_description: str = Field(min_length=3, max_length=1_000)
    body_parts: list[Literal["head", "torso", "left_arm", "right_arm", "left_leg", "right_leg", "whole_body"]] = Field(min_length=1)
    dance_style: str = Field(min_length=1, max_length=80)
    movement_direction: Literal["left", "right", "forward", "backward", "up", "down", "rotation", "stationary", "mixed", "unknown"]
    movement_difficulty: Literal["easy", "medium", "hard", "unknown"]
    confidence: float | None = Field(default=None, ge=0, le=1)
    uncertainty: str | None = Field(default=None, max_length=500)
    evidence_type: Literal["sampled_frames", "sampled_frames_and_keypoints", "mock_fixture"]
    analysis_mode: Literal["actual_vlm", "mock_vlm"]
    model_name: str = Field(min_length=1, max_length=160)
    model_version: str | None = Field(default=None, max_length=160)
    analyzed_at: datetime

    @model_validator(mode="after")
    def validate_evidence(self):
        if self.source_end_time <= self.source_start_time:
            raise ValueError("source_end_time must be later than source_start_time")
        if self.analysis_mode == "mock_vlm" and self.evidence_type != "mock_fixture":
            raise ValueError("Mock analysis must use mock_fixture evidence")
        if self.analysis_mode == "actual_vlm":
            if self.evidence_type == "mock_fixture":
                raise ValueError("Actual VLM analysis cannot use mock evidence")
            if not self.model_version:
                raise ValueError("Actual VLM analysis requires a model version")
        return self


class DatasetPermissionManifest(BaseModel):
    source_dataset: str = Field(min_length=1)
    file_name: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    terms_url: str = Field(min_length=8)
    academic_use_allowed: bool
    redistribution_allowed: bool = False
    verified_at: datetime
    note: str = Field(min_length=1)


def verify_permission_manifest(video_path: Path, manifest_path: Path) -> DatasetPermissionManifest:
    try:
        manifest = DatasetPermissionManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DanceVideoError("유효한 데이터 권한 manifest를 읽을 수 없습니다.") from exc
    if not manifest.academic_use_allowed:
        raise DanceVideoError("이 파일의 학술 사용 허용이 확인되지 않았습니다.")
    if manifest.file_name != video_path.name:
        raise DanceVideoError("권한 manifest의 파일명이 영상과 일치하지 않습니다.")
    digest = hashlib.sha256()
    with video_path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != manifest.sha256:
        raise DanceVideoError("권한 manifest의 SHA-256이 영상과 일치하지 않습니다.")
    return manifest


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def _ratio(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    denominator_value = float(denominator)
    return float(numerator) / denominator_value if denominator_value else 0.0


class VideoInspector:
    def __init__(self, input_root: Path = DEFAULT_INPUT_ROOT):
        self.input_root = input_root.resolve()

    def resolve(self, relative_path: str) -> Path:
        if not relative_path or "://" in relative_path:
            raise DanceVideoError("외부 URL이나 빈 경로는 허용하지 않습니다.")
        candidate = (self.input_root / relative_path).resolve()
        if not _inside(candidate, self.input_root):
            raise DanceVideoError("허용된 댄스 입력 폴더 밖의 파일에는 접근할 수 없습니다.")
        if not candidate.is_file():
            raise DanceVideoError("영상 파일이 존재하지 않습니다.")
        if candidate.suffix.casefold() not in ALLOWED_EXTENSIONS:
            raise DanceVideoError("허용 영상 형식은 MP4, MOV, WEBM입니다.")
        if candidate.stat().st_size > MAX_VIDEO_BYTES:
            raise DanceVideoError("영상 파일이 100MiB 제한을 초과합니다.")
        return candidate

    def inspect(self, relative_path: str, permission_status: str) -> VideoMetadata:
        path = self.resolve(relative_path)
        if permission_status not in {"project_owned", "dataset_terms_confirmed"}:
            raise DanceVideoError("사용 권한 상태가 확인된 로컬 영상만 검사할 수 있습니다.")
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            raise DanceVideoError("ffprobe가 설치되어 있지 않습니다.")
        command = [
            ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,avg_frame_rate,nb_frames:format=duration",
            "-of", "json", str(path),
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DanceVideoError("영상 메타데이터 검사에 실패했습니다.") from exc
        if result.returncode != 0:
            raise DanceVideoError("올바른 영상 파일로 해석할 수 없습니다.")
        try:
            payload = json.loads(result.stdout)
            stream = payload["streams"][0]
            duration = float(payload["format"]["duration"])
            fps = _ratio(stream["avg_frame_rate"])
            raw_frames = stream.get("nb_frames")
            frame_count = int(raw_frames) if raw_frames not in {None, "N/A"} else int(round(duration * fps))
            metadata = VideoMetadata(
                video_id=path.stem,
                path=str(path),
                extension=path.suffix.casefold(),
                size_bytes=path.stat().st_size,
                duration_seconds=duration,
                frame_count=frame_count,
                width=int(stream["width"]),
                height=int(stream["height"]),
                fps=fps,
                permission_status=permission_status,
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise DanceVideoError("영상 메타데이터가 비어 있거나 올바르지 않습니다.") from exc
        return metadata


@contextmanager
def sampled_frames(
    metadata: VideoMetadata,
    start_time: float = 0.0,
    end_time: float | None = None,
    frame_count: int = 8,
    max_width: int = 640,
    temp_root: Path = DEFAULT_TEMP_ROOT,
):
    """Extract a bounded set of JPEGs and always delete the temporary directory."""
    end_time = metadata.duration_seconds if end_time is None else end_time
    if start_time < 0 or end_time <= start_time or end_time > metadata.duration_seconds:
        raise DanceVideoError("프레임 추출 시간 구간이 영상 범위를 벗어났습니다.")
    if not 1 <= frame_count <= MAX_EXTRACTED_FRAMES:
        raise DanceVideoError(f"추출 프레임 수는 1~{MAX_EXTRACTED_FRAMES}개여야 합니다.")
    if not 160 <= max_width <= 1_280:
        raise DanceVideoError("프레임 너비는 160~1280px 범위여야 합니다.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise DanceVideoError("ffmpeg가 설치되어 있지 않습니다.")
    temp_root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="vlm_frames_", dir=temp_root))
    try:
        duration = end_time - start_time
        fps_filter = frame_count / duration
        output = directory / "frame_%02d.jpg"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-ss", f"{start_time:.3f}", "-t", f"{duration:.3f}", "-i", metadata.path,
            "-vf", f"fps={fps_filter:.8f},scale='min({max_width},iw)':-2",
            "-frames:v", str(frame_count), str(output),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
        if result.returncode != 0:
            raise DanceVideoError("제한 프레임 추출에 실패했습니다.")
        paths = sorted(directory.glob("frame_*.jpg"))
        if not paths:
            raise DanceVideoError("추출된 프레임이 없습니다.")
        interval = duration / len(paths)
        frames = [
            FrameSample(index=index, timestamp_seconds=round(start_time + (index + 0.5) * interval, 4), path=str(path))
            for index, path in enumerate(paths)
        ]
        yield frames
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def mock_analysis(video_id: str = "project-owned-step17-demo") -> dict:
    """Explicitly fake fixture for schema/UI tests; never presented as model output."""
    return VLMAnalysis(
        video_id=video_id,
        source_dataset="project_owned_synthetic_demo",
        source_start_time=0.0,
        source_end_time=2.0,
        movement_description="테스트 스틱 피겨가 좌우로 이동하고 양팔 위치를 바꾸는 합성 동작입니다.",
        body_parts=["left_arm", "right_arm", "left_leg", "right_leg"],
        dance_style="synthetic_test_motion",
        movement_direction="mixed",
        movement_difficulty="easy",
        confidence=None,
        uncertainty="실제 VLM 추론이 아닌 고정 테스트 fixture입니다.",
        evidence_type="mock_fixture",
        analysis_mode="mock_vlm",
        model_name="no_model_mock_fixture",
        model_version=None,
        analyzed_at=datetime.now(timezone.utc),
    ).model_dump(mode="json")


def vlm_runtime_status() -> dict:
    """Read-only readiness report. It does not import a model or access a network."""
    model_path = os.environ.get("AI_MUSIC_SCOUT_VLM_MODEL_PATH", "")
    return {
        "available": False,
        "mode": "not_loaded",
        "candidate_model": "Qwen/Qwen3-VL-4B-Instruct",
        "local_model_path_configured": bool(model_path),
        "download_allowed": False,
        "message": "실제 VLM은 GPU 서버에서 로컬 파일과 고정 revision을 확인한 뒤 활성화해야 합니다.",
    }
