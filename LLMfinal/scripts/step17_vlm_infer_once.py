"""One bounded Qwen3-VL inference using only an already-downloaded local model.

This script deliberately refuses CPU execution and never calls from_pretrained on
a remote model ID. Run it only on the approved Ubuntu GPU server.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.vlm_dance import VLMAnalysis, VideoInspector, sampled_frames, verify_permission_manifest


def _json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("모델 출력에서 JSON 객체를 찾지 못했습니다.")
    return json.loads(text[start:end + 1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--video", required=True, help="Path relative to --input-root")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-version", required=True, help="Pinned Hugging Face revision or local manifest ID")
    parser.add_argument("--permission-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=4, choices=range(2, 9))
    args = parser.parse_args()

    if not args.model_dir.is_dir() or not (args.model_dir / "config.json").is_file():
        raise SystemExit("검증된 로컬 모델 디렉터리와 config.json이 필요합니다. 자동 다운로드하지 않습니다.")

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU가 없어 실제 VLM 실행을 중단합니다.")

    inspector = VideoInspector(args.input_root)
    metadata = inspector.inspect(args.video, "dataset_terms_confirmed")
    verify_permission_manifest(Path(metadata.path), args.permission_manifest)

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    model_path = str(args.model_dir.resolve())
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        low_cpu_mem_usage=True,
    )

    with sampled_frames(metadata, frame_count=args.frames, max_width=512) as frames:
        frame_urls = [Path(frame.path).resolve().as_uri() for frame in frames]
        prompt = (
            "Return one JSON object only. Describe visible movement without identifying the dancer. "
            "Do not infer emotion, skill, quality, or music. Required keys: movement_description, "
            "body_parts, dance_style, movement_direction, movement_difficulty, uncertainty. "
            "body_parts must use head, torso, left_arm, right_arm, left_leg, right_leg, whole_body. "
            "movement_direction must use left, right, forward, backward, up, down, rotation, stationary, mixed, unknown."
        )
        messages = [{"role": "user", "content": [{"type": "video", "video": frame_urls, "sample_fps": "1"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
        )
        if videos is not None:
            videos, video_metadata = zip(*videos)
            videos, video_metadata = list(videos), list(video_metadata)
        else:
            video_metadata = None
        inputs = processor(
            text=[text], images=images, videos=videos, video_metadata=video_metadata,
            return_tensors="pt", do_resize=False, **video_kwargs,
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        trimmed = generated[:, inputs.input_ids.shape[1]:]
        raw = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    model_payload = _json_object(raw)
    result = VLMAnalysis(
        video_id=metadata.video_id,
        source_dataset="AIST Dance DB authorized local sample",
        source_start_time=0.0,
        source_end_time=metadata.duration_seconds,
        movement_description=model_payload.get("movement_description", ""),
        body_parts=model_payload.get("body_parts", []),
        dance_style=model_payload.get("dance_style", "unknown"),
        movement_direction=model_payload.get("movement_direction", "unknown"),
        movement_difficulty=model_payload.get("movement_difficulty", "unknown"),
        confidence=None,
        uncertainty=model_payload.get("uncertainty"),
        evidence_type="sampled_frames",
        analysis_mode="actual_vlm",
        model_name="Qwen/Qwen3-VL-4B-Instruct",
        model_version=args.model_version,
        analyzed_at=datetime.now(timezone.utc),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps({"saved": str(args.output), "actual_vlm": True}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
