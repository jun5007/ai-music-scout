from __future__ import annotations

import json
from pathlib import Path

from app.main import app
from app.player_pilot import CONFIG_PATH, PlayerPilotService


ROOT = Path(__file__).resolve().parents[1]


def _authorized_config() -> dict:
    return {
        "version": 1,
        "provider": "soundcloud",
        "enabled": True,
        "track_url": "https://soundcloud.com/approved-creator/approved-ai-track",
        "title": "Approved AI Track",
        "creator": "Approved Creator",
        "source_url_provided_by_user": True,
        "ai_generated_confirmed": True,
        "creator_permission_confirmed": True,
        "soundcloud_embed_enabled_confirmed": True,
        "permission_evidence": "Creator supplied the official embed code for this local pilot.",
        "rights_scope": "local_noncommercial_pilot_only",
    }


def test_default_pilot_is_permission_gated_and_has_no_track() -> None:
    status = PlayerPilotService(CONFIG_PATH).status()
    assert status["active"] is False
    assert status["permission_status"] == "unverified"
    assert status["track_url"] is None
    assert status["embed_url"] is None
    assert status["widget_api_url"] is None
    assert status["blockers"]


def test_all_confirmations_are_required_before_widget_activation(tmp_path: Path) -> None:
    config = _authorized_config()
    config["creator_permission_confirmed"] = False
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    status = PlayerPilotService(path).status()
    assert status["active"] is False
    assert status["embed_url"] is None
    assert any("creator_permission_confirmed" in blocker for blocker in status["blockers"])


def test_authorized_public_track_uses_official_soundcloud_widget(tmp_path: Path) -> None:
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(_authorized_config()), encoding="utf-8")
    status = PlayerPilotService(path).status()
    assert status["active"] is True
    assert status["permission_status"] == "verified_for_pilot"
    assert status["widget_api_url"] == "https://w.soundcloud.com/player/api.js"
    assert status["embed_url"].startswith("https://w.soundcloud.com/player/?url=")
    assert "auto_play=false" in status["embed_url"]


def test_non_soundcloud_or_private_token_url_is_rejected(tmp_path: Path) -> None:
    for track_url in (
        "https://example.com/artist/track",
        "https://soundcloud.com/artist/track?secret_token=s-test",
    ):
        config = _authorized_config()
        config["track_url"] = track_url
        path = tmp_path / ("pilot-" + str(abs(hash(track_url))) + ".json")
        path.write_text(json.dumps(config), encoding="utf-8")
        assert PlayerPilotService(path).status()["active"] is False


def test_pilot_route_and_assets_keep_audio_extraction_out() -> None:
    paths = {route.path for route in app.routes}
    assert "/player-pilot" in paths
    template = (ROOT / "app" / "templates" / "player_pilot.html").read_text(encoding="utf-8")
    script = (ROOT / "app" / "static" / "player_pilot.js").read_text(encoding="utf-8")
    assert "w.soundcloud.com" not in template
    assert "pilot.active" in template
    assert template.count("<audio") == 1
    assert 'id="local-demo-audio"' in template
    assert "stream_url" not in template + script
    assert "SC.Widget" in script
    assert "Events.PLAY_PROGRESS" in script
    assert "widget.play()" in script and "widget.pause()" in script
