"""Safe standard representation for keypoint summaries.

AIST++ publishes pickle annotations. This module deliberately does not unpickle
untrusted files; the official API/trusted conversion step belongs on the GPU server.
"""

from __future__ import annotations

import math
from pydantic import BaseModel, Field


class KeypointError(ValueError):
    pass


class KeypointSummary(BaseModel):
    frame_count: int = Field(gt=1)
    joint_count: int = Field(default=17)
    mean_joint_displacement: float = Field(ge=0)
    max_joint_displacement: float = Field(ge=0)
    transition_frame: int | None = Field(default=None, ge=1)
    source_format: str = "synthetic_or_trusted_converted_json"
    actual_aist_parser_verified: bool = False


def summarize_keypoints(frames: list[list[list[float]]]) -> dict:
    """Summarize trusted, already-decoded frames shaped (N, 17, 3)."""
    if len(frames) < 2:
        raise KeypointError("관절 프레임은 최소 2개가 필요합니다.")
    for frame in frames:
        if len(frame) != 17 or any(len(joint) != 3 for joint in frame):
            raise KeypointError("관절 데이터 shape은 (N, 17, 3)이어야 합니다.")
        if any(not math.isfinite(float(value)) for joint in frame for value in joint):
            raise KeypointError("관절 좌표에는 유한한 숫자만 허용됩니다.")
    per_frame = []
    for previous, current in zip(frames, frames[1:]):
        distances = []
        for before, after in zip(previous, current):
            distances.append(math.sqrt(sum((float(b) - float(a)) ** 2 for a, b in zip(before, after))))
        per_frame.append(sum(distances) / len(distances))
    maximum = max(per_frame)
    transition = per_frame.index(maximum) + 1 if maximum > 0 else None
    return KeypointSummary(
        frame_count=len(frames),
        mean_joint_displacement=sum(per_frame) / len(per_frame),
        max_joint_displacement=maximum,
        transition_frame=transition,
    ).model_dump()
