"""Generate one original, non-musical battle test tone with Python stdlib only."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "app" / "static" / "demo" / "step16_original_test_sound_b.wav"


def main() -> None:
    sample_rate = 22_050
    seconds = 20
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUTPUT), "wb") as wav:
        wav.setparams((1, 2, sample_rate, sample_rate * seconds, "NONE", "not compressed"))
        for index in range(sample_rate * seconds):
            t = index / sample_rate
            beat = int(t * 2) % 4
            frequency = (220.0, 277.18, 329.63, 246.94)[beat]
            envelope = min(1.0, (t % 0.5) * 8) * max(0.0, 1 - (t % 0.5) * 1.4)
            value = int(7_500 * envelope * math.sin(2 * math.pi * frequency * t))
            wav.writeframesraw(struct.pack("<h", value))
    print(f"created={OUTPUT} bytes={OUTPUT.stat().st_size}")


if __name__ == "__main__":
    main()
