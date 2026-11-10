"""Waveform augmentation for training (Phase F1): speed 0.9-1.1, synthetic room reverb (RT60 0.25-0.5 s), noise 10-20 dB SNR.

Same signal model as the evaluation shifts in `shift_audio.py`, with continuous random parameters. Pure numpy/scipy, no
external data. `augment_waveform(audio, rng)` is deterministic for a given numpy Generator.
"""
from __future__ import annotations

from math import gcd

import numpy as np

from training_code.asr_round2.shift_audio import apply_condition

SPEED_RANGE = (0.9, 1.1)
SNR_RANGE_DB = (10.0, 20.0)
P_REVERB = 0.5
P_NOISE = 0.5


def change_speed(audio: np.ndarray, factor: float) -> np.ndarray:
    """factor > 1 plays faster (shorter); pitch moves with it. Rational resampling with 1% resolution."""
    from scipy.signal import resample_poly
    up, down = 100, max(1, int(round(100 * factor)))
    g = gcd(up, down)
    return resample_poly(audio, up // g, down // g).astype(np.float32)


def add_noise(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = float(np.mean(audio ** 2)) + 1e-12
    return (audio + rng.normal(0.0, np.sqrt(power / 10 ** (snr_db / 10)), len(audio))).astype(np.float32)


def augment_waveform(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    x = change_speed(x, float(rng.uniform(*SPEED_RANGE)))
    if rng.random() < P_REVERB:
        x = apply_condition(x, "reverb", rng)
    if rng.random() < P_NOISE:
        x = add_noise(x, float(rng.uniform(*SNR_RANGE_DB)), rng)
    return np.clip(x, -1.0, 1.0).astype(np.float32)
