"""Permission-gated, project-owned blind battle pilot."""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "step16_battle_demo.json"
DEFAULT_STORE = PROJECT_ROOT / "data" / "processed" / "community" / "battle_votes.json"


class BattleValidationError(ValueError):
    pass


class BattleService:
    def __init__(self, config_path: Path = DEFAULT_CONFIG, store_path: Path = DEFAULT_STORE):
        self.config_path = config_path
        self.store_path = store_path
        self._lock = threading.Lock()

    def _config(self) -> dict:
        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BattleValidationError("배틀 데모 설정을 읽을 수 없습니다.") from exc
        tracks = cfg.get("tracks", [])
        if len(tracks) != 2 or {track.get("side") for track in tracks} != {"A", "B"}:
            raise BattleValidationError("배틀에는 A/B 두 곡이 필요합니다.")
        for track in tracks:
            if not track.get("project_owned") or track.get("actual_ai_music"):
                raise BattleValidationError("프로젝트 소유 비-AI 데모 음원만 사용할 수 있습니다.")
            local = PROJECT_ROOT / track["local_path"]
            if not local.is_file():
                raise BattleValidationError(f"데모 음원이 없습니다: {local.name}")
        return cfg

    def public_state(self) -> dict:
        cfg = self._config()
        return {
            "battle_id": cfg["battle_id"],
            "tracks": [{"side": t["side"], "audio_path": t["static_url"]} for t in cfg["tracks"]],
            "identity_hidden": True,
            "notice": "프로젝트 자체 제작 테스트 사운드이며 실제 AI 음악 비교가 아닙니다.",
        }

    def _read_votes(self) -> dict:
        if not self.store_path.exists():
            return {"version": 1, "votes": {}}
        try:
            return json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BattleValidationError("배틀 투표 파일을 읽을 수 없습니다.") from exc

    def vote(self, battle_id: str, voter_id: str, choice: str, reason: str = "") -> dict:
        cfg = self._config()
        if battle_id != cfg["battle_id"]:
            raise BattleValidationError("존재하지 않는 배틀입니다.")
        try:
            voter_id = str(uuid.UUID(voter_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise BattleValidationError("투표자 식별자는 익명 UUID여야 합니다.") from exc
        choice = choice.upper()
        if choice not in {"A", "B"}:
            raise BattleValidationError("A 또는 B만 선택할 수 있습니다.")
        reason = " ".join(reason.strip().split())
        if len(reason) > 300:
            raise BattleValidationError("선택 이유는 300자 이하여야 합니다.")
        with self._lock:
            payload = self._read_votes()
            votes = payload.setdefault("votes", {}).setdefault(battle_id, {})
            if voter_id in votes:
                raise BattleValidationError("이 브라우저에서는 이미 투표했습니다.")
            votes[voter_id] = {"choice": choice, "reason": reason}
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.store_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, self.store_path)
        return self.results(battle_id, reveal=True)

    def results(self, battle_id: str, reveal: bool = False) -> dict:
        cfg = self._config()
        if battle_id != cfg["battle_id"]:
            raise BattleValidationError("존재하지 않는 배틀입니다.")
        values = self._read_votes().get("votes", {}).get(battle_id, {}).values()
        choices = [value.get("choice") if isinstance(value, dict) else value for value in values]
        counts = {"A": sum(v == "A" for v in choices), "B": sum(v == "B" for v in choices)}
        total = counts["A"] + counts["B"]
        result = {"counts": counts, "total": total}
        if reveal:
            result["tracks"] = [{"side": t["side"], "label": t["label"]} for t in cfg["tracks"]]
        return result


battle_service = BattleService()
