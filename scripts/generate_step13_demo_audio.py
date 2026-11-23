"""Generate the original STEP 13 local player test sound with stdlib only.

This deterministic WAV is a project-owned technical demo. It is not an AI
generated song and must not be added to the Suno catalog or quality metrics.
"""

from __future__ import annotations

import hashlib
import math
import random
import struct
import wave
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "app" / "static" / "demo" / "step13_original_test_sound.wav"
SAMPLE_RATE = 22_050
DURATION_SECONDS = 20
AMPLITUDE = 0.34


def _sample_at(index: int, rng: random.Random) -> float:
    """Create an original ambient test texture, not a copied melody."""
    t = index / SAMPLE_RATE
    segment = int(t // 4)
    roots = (146.83, 174.61, 130.81, 164.81, 146.83)
    root = roots[min(segment, len(roots) - 1)]
    phase = t - segment * 4
    fade = min(1.0, phase / 0.35, (4.0 - phase) / 0.55)
    fade = max(0.0, fade)
    pulse = 0.72 + 0.28 * math.sin(2 * math.pi * 0.23 * t)
    tone = (
        0.58 * math.sin(2 * math.pi * root * t)
        + 0.25 * math.sin(2 * math.pi * root * 1.498 * t + 0.6)
        + 0.12 * math.sin(2 * math.pi * root * 2.003 * t + 1.1)
    )
    shimmer = 0.05 * math.sin(2 * math.pi * (620 + 18 * math.sin(t * 0.7)) * t)
    noise = rng.uniform(-1.0, 1.0) * 0.012
    global_fade = min(1.0, t / 0.8, (DURATION_SECONDS - t) / 1.2)
    return (tone * fade * pulse + shimmer + noise) * max(0.0, global_fade)


def generate(output: Path = OUTPUT) -> tuple[Path, str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(13_2026)
    frame_count = SAMPLE_RATE * DURATION_SECONDS
    with wave.open(str(output), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        for index in range(frame_count):
            value = max(-1.0, min(1.0, _sample_at(index, rng)))
            wav.writeframesraw(struct.pack("<h", int(value * AMPLITUDE * 32767)))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return output, digest


if __name__ == "__main__":
    path, sha256 = generate()
    print(f"generated={path}")
    print(f"duration_seconds={DURATION_SECONDS}")
    print(f"sample_rate={SAMPLE_RATE}")
    print(f"sha256={sha256}")

