"""Read a WAV file as a mono float32 array at a fixed sample rate."""
from __future__ import annotations

import wave
from math import gcd
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def load_audio(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """PCM WAV (8, 16 or 32 bit) -> mono float32 in [-1, 1] at `sr` Hz. Resamples only when the rate differs."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    try:
        with wave.open(str(path), "rb") as w:
            rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        raise ValueError(f"{path.name}: not a PCM WAV file ({e}); convert it to WAV first") from e

    if width == 1:                                   # unsigned 8 bit
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path.name}: {8 * width}-bit samples are not supported")

    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != sr:
        from scipy.signal import resample_poly
        g = gcd(rate, sr)
        x = resample_poly(x, sr // g, rate // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)
