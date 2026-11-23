from __future__ import annotations

import json
import wave
from pathlib import Path

from app.local_audio import LocalAudioRegistry
from app.main import app


ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "app" / "static" / "demo" / "step13_original_test_sound.wav"


def test_generated_demo_wav_is_twenty_seconds_and_mono() -> None:
    assert AUDIO.is_file()
    with wave.open(str(AUDIO), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 22_050
        assert wav.getnframes() == 22_050 * 20


def test_demo_registry_is_separate_and_permission_allowed() -> None:
    demo = LocalAudioRegistry().active_demo()
    assert demo["allowed"] is True
    assert demo["source_kind"] == "local_project_demo"
    assert demo["actual_ai_music"] is False
    assert demo["permission_status"] == "project_owned_demo"
    assert demo["static_url"].endswith("step13_original_test_sound.wav")


def test_unverified_audio_source_is_blocked(tmp_path: Path) -> None:
    config = json.loads((ROOT / "config" / "step13_audio_sources.json").read_text(encoding="utf-8"))
    config["sources"][0]["permission_status"] = "unverified"
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    demo = LocalAudioRegistry(path).active_demo()
    assert demo["allowed"] is False
    assert demo["static_url"] is None


def test_player_page_declares_local_audio_without_autoplay() -> None:
    assert "/player-pilot" in {route.path for route in app.routes}
    template = (ROOT / "app" / "templates" / "player_pilot.html").read_text(encoding="utf-8")
    audio_tag = template.split('id="local-demo-audio"', 1)[1].split(">", 1)[0]
    assert 'src="{{ local_demo.static_url }}"' in audio_tag
    assert "autoplay" not in audio_tag
    assert "실제 AI 생성 음악이 아니며" in template


def test_demo_evaluation_is_isolated_from_step11_metrics() -> None:
    script = (ROOT / "app" / "static" / "player_pilot.js").read_text(encoding="utf-8")
    assert "ai-music-scout-step13-demo-" in script
    assert "excluded_from_search_metrics: true" in script
    assert "/api/evaluation/ratings" not in script
    assert "audio.play()" in script
    assert "audio.pause()" in script
    assert 'audio.addEventListener("ended"' in script

