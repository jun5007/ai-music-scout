"""Permission-gated SoundCloud official widget pilot configuration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "step12_player_pilot.json"
CONFIG_PATH = Path(
    os.environ.get("AI_MUSIC_SCOUT_PLAYER_PILOT_CONFIG", DEFAULT_CONFIG_PATH)
).expanduser().resolve()


class PlayerPilotConfigError(ValueError):
    pass


class PlayerPilotService:
    REQUIRED_CONFIRMATIONS = (
        "source_url_provided_by_user",
        "ai_generated_confirmed",
        "creator_permission_confirmed",
        "soundcloud_embed_enabled_confirmed",
    )

    def __init__(self, config_path: Path = CONFIG_PATH):
        self.config_path = Path(config_path).resolve()

    @staticmethod
    def _valid_public_track_url(value: Any) -> bool:
        if not isinstance(value, str) or not value:
            return False
        parsed = urlparse(value)
        if parsed.scheme != "https" or parsed.hostname not in {"soundcloud.com", "www.soundcloud.com"}:
            return False
        # Public track URLs normally contain uploader and track slug. Do not
        # accept secret-token or other query parameters in the tracked config.
        return len([part for part in parsed.path.split("/") if part]) >= 2 and not parsed.query

    def _read(self) -> dict[str, Any]:
        if not self.config_path.is_file():
            raise PlayerPilotConfigError("STEP 12 플레이어 설정 파일이 없습니다.")
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PlayerPilotConfigError("STEP 12 플레이어 설정을 읽을 수 없습니다.") from exc
        if data.get("provider") != "soundcloud":
            raise PlayerPilotConfigError("공식 SoundCloud 플레이어만 허용됩니다.")
        return data

    def status(self) -> dict[str, Any]:
        config = self._read()
        blockers: list[str] = []
        if not config.get("enabled", False):
            blockers.append("파일럿 활성화가 승인되지 않았습니다.")
        if not self._valid_public_track_url(config.get("track_url")):
            blockers.append("사용자가 제공한 공개 SoundCloud 곡 URL이 없습니다.")
        for field in self.REQUIRED_CONFIRMATIONS:
            if config.get(field) is not True:
                blockers.append(f"필수 확인 누락: {field}")
        for field in ("title", "creator", "permission_evidence"):
            if not isinstance(config.get(field), str) or not config[field].strip():
                blockers.append(f"필수 정보 누락: {field}")

        active = not blockers
        track_url = config.get("track_url") if active else None
        embed_url = None
        if active and track_url:
            params = (
                f"url={quote(track_url, safe='')}"
                "&auto_play=false&hide_related=true&show_comments=false"
                "&show_user=true&show_reposts=false&visual=false"
            )
            embed_url = f"https://w.soundcloud.com/player/?{params}"

        return {
            "active": active,
            "provider": "soundcloud",
            "track_url": track_url,
            "embed_url": embed_url,
            "title": config.get("title") if active else None,
            "creator": config.get("creator") if active else None,
            "ai_generated_confirmed": config.get("ai_generated_confirmed") is True,
            "permission_evidence": config.get("permission_evidence") if active else None,
            "blockers": blockers,
            "widget_api_url": "https://w.soundcloud.com/player/api.js" if active else None,
            "permission_status": "verified_for_pilot" if active else "unverified",
        }


player_pilot_service = PlayerPilotService()
