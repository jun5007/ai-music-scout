"""Permission-aware local audio source registry for the player pilot."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = (PROJECT_ROOT / "app" / "static").resolve()
REGISTRY_PATH = PROJECT_ROOT / "config" / "step13_audio_sources.json"
ALLOWED_KINDS = {"local_project_demo", "authorized_local_audio"}
ALLOWED_PERMISSIONS = {"project_owned_demo", "verified_for_internal_playback"}


class LocalAudioConfigError(ValueError):
    pass


def _safe_static_file(relative_value: Any) -> Path | None:
    if not isinstance(relative_value, str) or not relative_value:
        return None
    relative = PurePosixPath(relative_value)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    resolved = (STATIC_ROOT / Path(*relative.parts)).resolve()
    try:
        resolved.relative_to(STATIC_ROOT)
    except ValueError:
        return None
    return resolved


class LocalAudioRegistry:
    def __init__(self, registry_path: Path = REGISTRY_PATH):
        self.registry_path = Path(registry_path).resolve()

    def active_demo(self) -> dict[str, Any]:
        try:
            registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LocalAudioConfigError("STEP 13 오디오 소스 설정을 읽을 수 없습니다.") from exc

        active_id = registry.get("active_demo_id")
        sources = registry.get("sources")
        if not isinstance(sources, list):
            raise LocalAudioConfigError("STEP 13 오디오 소스 목록이 올바르지 않습니다.")
        source = next((item for item in sources if item.get("id") == active_id), None)
        if not isinstance(source, dict):
            raise LocalAudioConfigError("활성 STEP 13 데모 오디오를 찾을 수 없습니다.")

        blockers: list[str] = []
        if source.get("enabled") is not True:
            blockers.append("오디오 소스가 비활성화되어 있습니다.")
        if source.get("source_kind") not in ALLOWED_KINDS:
            blockers.append("내부 재생이 허용된 소스 유형이 아닙니다.")
        if source.get("permission_status") not in ALLOWED_PERMISSIONS:
            blockers.append("내부 재생 이용 허가가 검증되지 않았습니다.")
        if source.get("internal_playback_allowed") is not True:
            blockers.append("내부 재생 허용 플래그가 없습니다.")
        if not isinstance(source.get("permission_evidence"), str) or not source["permission_evidence"].strip():
            blockers.append("이용 허가 증빙 설명이 없습니다.")
        if source.get("catalog_linked") is not False:
            blockers.append("데모 소스가 Suno 카탈로그와 분리되지 않았습니다.")

        audio_file = _safe_static_file(source.get("static_path"))
        if audio_file is None or not audio_file.is_file():
            blockers.append("안전한 데모 오디오 파일을 찾을 수 없습니다.")

        allowed = not blockers
        return {
            "allowed": allowed,
            "id": source.get("id"),
            "title": source.get("title"),
            "creator": source.get("creator"),
            "source_kind": source.get("source_kind"),
            "static_url": f"/static/{source['static_path']}" if allowed else None,
            "actual_ai_music": source.get("actual_ai_music") is True,
            "permission_status": source.get("permission_status"),
            "permission_evidence": source.get("permission_evidence"),
            "notice": source.get("notice"),
            "original_external_url": source.get("original_external_url"),
            "blockers": blockers,
        }


local_audio_registry = LocalAudioRegistry()

