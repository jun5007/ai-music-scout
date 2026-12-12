"""Display one selected STEP 22 source_prompt locally without persisting it."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from uuid import UUID


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "processed" / "suno_catalog.sqlite"
MANIFEST = ROOT / "data" / "processed" / "lyrics_review" / "step22_selection_manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="로컬 터미널에 선택한 1곡의 source_prompt를 표시합니다.")
    parser.add_argument("--song-id", required=True)
    parser.add_argument("--acknowledge-local-only", action="store_true")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    if not args.acknowledge_local_only:
        raise SystemExit("원문을 로컬 화면에만 표시하려면 --acknowledge-local-only를 추가하세요.")
    song_id = str(UUID(args.song_id))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = {row["song_id"] for row in manifest["records"]}
    if song_id not in selected:
        raise SystemExit("STEP 22 검토 대상으로 선정된 song_id가 아닙니다.")
    connection = sqlite3.connect(f"file:{args.catalog.resolve().as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    row = connection.execute("SELECT title, source_prompt FROM songs WHERE song_id = ?", (song_id,)).fetchone()
    connection.close()
    if row is None:
        raise SystemExit("카탈로그에서 곡을 찾을 수 없습니다.")
    title, prompt = row
    print("주의: 아래 원문을 복사해 Git, 보고서, 공개 API에 저장하지 마세요.")
    print(f"song_id: {song_id}\ntitle: {title}\n")
    print(prompt or "[비어 있음]")


if __name__ == "__main__":
    main()
