from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.aist_keypoints import KeypointError, summarize_keypoints
from app.dance import DancePlan, build_choreography_prompt, create_plan
from app.dance_render import RenderError, timeline_for_plan
from app.vlm_dance import (
    MAX_VIDEO_BYTES,
    DanceVideoError,
    VLMAnalysis,
    VideoInspector,
    mock_analysis,
    verify_permission_manifest,
    vlm_runtime_status,
)


SONG = {
    "song_id": "song-1",
    "title": "Test Dance",
    "tags": ["k-pop", "energetic"],
    "raw_tags": "k-pop, energetic",
}


def test_video_path_is_confined_and_extension_checked(tmp_path: Path):
    inspector = VideoInspector(tmp_path)
    (tmp_path / "bad.txt").write_text("not a video", encoding="utf-8")
    with pytest.raises(DanceVideoError, match="허용 영상 형식"):
        inspector.resolve("bad.txt")
    with pytest.raises(DanceVideoError, match="밖의 파일"):
        inspector.resolve("../escape.mp4")
    with pytest.raises(DanceVideoError, match="외부 URL"):
        inspector.resolve("https://example.com/video.mp4")


def test_video_size_limit_is_checked_before_decode(tmp_path: Path):
    video = tmp_path / "large.mp4"
    with video.open("wb") as handle:
        handle.truncate(MAX_VIDEO_BYTES + 1)
    with pytest.raises(DanceVideoError, match="100MiB"):
        VideoInspector(tmp_path).resolve(video.name)


def test_invalid_video_file_is_rejected_by_probe(tmp_path: Path):
    (tmp_path / "broken.mp4").write_bytes(b"not-video")
    with pytest.raises(DanceVideoError, match="올바른 영상"):
        VideoInspector(tmp_path).inspect("broken.mp4", "project_owned")


def test_mock_schema_cannot_be_mislabeled_as_actual():
    payload = mock_analysis()
    assert VLMAnalysis.model_validate(payload).analysis_mode == "mock_vlm"
    payload["analysis_mode"] = "actual_vlm"
    with pytest.raises(ValidationError):
        VLMAnalysis.model_validate(payload)


def test_vlm_schema_rejects_empty_evidence_and_bad_time():
    payload = mock_analysis()
    payload["source_end_time"] = 0
    with pytest.raises(ValidationError):
        VLMAnalysis.model_validate(payload)
    payload = mock_analysis()
    payload["movement_description"] = ""
    with pytest.raises(ValidationError):
        VLMAnalysis.model_validate(payload)


def test_keypoint_summary_uses_synthetic_data_only():
    frames = []
    for frame_index in range(3):
        frames.append([[float(frame_index), float(joint), 0.0] for joint in range(17)])
    summary = summarize_keypoints(frames)
    assert summary["frame_count"] == 3
    assert summary["joint_count"] == 17
    assert summary["actual_aist_parser_verified"] is False
    with pytest.raises(KeypointError):
        summarize_keypoints([[[0, 0, 0]]])


def test_mock_vlm_can_feed_safe_eight_count_plan_and_prompt():
    analysis = mock_analysis()
    plan = DancePlan.model_validate(create_plan(SONG, "kpop", "easy", analysis))
    assert len(plan.steps) == 8
    assert plan.analysis_mode == "mock_vlm"
    assert plan.beat_synchronized is False
    assert plan.vlm_evidence["evidence_type"] == "mock_fixture"
    prompt = build_choreography_prompt(SONG, "kpop", "easy", analysis)
    assert "그대로 복제하지 말고" in prompt
    assert "비트를 분석했다고 주장하지" in prompt


def test_render_timeline_requires_eight_counts():
    plan = create_plan(SONG, "easy")
    timeline = timeline_for_plan(plan, duration_seconds=8)
    assert len(timeline) == 8
    assert timeline[-1]["end_seconds"] == 8
    with pytest.raises(RenderError):
        timeline_for_plan({"steps": plan["steps"][:7]})


def test_vlm_status_never_claims_model_is_loaded(monkeypatch):
    monkeypatch.delenv("AI_MUSIC_SCOUT_VLM_MODEL_PATH", raising=False)
    status = vlm_runtime_status()
    assert status["available"] is False
    assert status["download_allowed"] is False


def test_permission_manifest_must_match_file_hash(tmp_path: Path):
    video = tmp_path / "authorized.mp4"
    video.write_bytes(b"project-test-video")
    manifest = tmp_path / "permission.json"
    payload = {
        "source_dataset": "test fixture",
        "file_name": video.name,
        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "terms_url": "https://example.test/terms",
        "academic_use_allowed": True,
        "redistribution_allowed": False,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "note": "Unit-test fixture only",
    }
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    assert verify_permission_manifest(video, manifest).academic_use_allowed is True
    payload["sha256"] = "0" * 64
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DanceVideoError, match="SHA-256"):
        verify_permission_manifest(video, manifest)
