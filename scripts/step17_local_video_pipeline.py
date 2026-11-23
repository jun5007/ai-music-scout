"""Create and validate a tiny project-owned silent video; no dataset/model access."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dance_render import RenderSpec, render_test_preview
from app.vlm_dance import DEFAULT_INPUT_ROOT, VideoInspector, sampled_frames


def main() -> int:
    rendered = render_test_preview(
        "step17_project_owned_motion_demo.mp4",
        RenderSpec(duration_seconds=2.0, fps=12, width=360, height=640),
        output_root=DEFAULT_INPUT_ROOT,
    )
    inspector = VideoInspector(DEFAULT_INPUT_ROOT)
    metadata = inspector.inspect("step17_project_owned_motion_demo.mp4", "project_owned")
    with sampled_frames(metadata, frame_count=4, max_width=320) as frames:
        extracted = [frame.model_dump() for frame in frames]
        temporary_files_exist_during_context = all(Path(frame.path).is_file() for frame in frames)
    cleaned = all(not Path(frame["path"]).exists() for frame in extracted)
    print(json.dumps({
        "render": rendered,
        "metadata": metadata.model_dump(),
        "sampled_frames": extracted,
        "temporary_files_exist_during_context": temporary_files_exist_during_context,
        "temporary_files_cleaned": cleaned,
        "actual_vlm_run": False,
    }, ensure_ascii=False, indent=2))
    return 0 if cleaned and temporary_files_exist_during_context else 1


if __name__ == "__main__":
    raise SystemExit(main())
