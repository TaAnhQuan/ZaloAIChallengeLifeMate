"""Seeded, deterministic shifted copies of a manifest's audio (the originals are never touched).

Conditions: noise15 / noise10 (white noise at that SNR), reverb (seeded synthetic room impulse response, no external
data), speed090 / speed110 (0.9x / 1.1x playback, pitch moves with it), codec (8 kHz sampling + mu-law 8 bit, like a
phone line). Each clip and condition gets its own RNG seeded from (clip sha256, condition, seed), so reruns reproduce
the same samples. A "mixed" manifest gives every clip ONE condition (chosen by the same hash), which keeps a shifted
evaluation as cheap as a clean one.
  python -m training_code.asr_round2.shift_audio --manifest .runtime/asr-finetune/data/holdout.jsonl --name holdout
Output: .runtime/asr-finetune/round2/shifted/<name>/<condition>/<id>/<file>.wav  and  shifted/<name>__<condition>.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from math import gcd
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import DATA_ROOT, R2, HashCache, read_jsonl, write_jsonl  # noqa: E402

SR = 16000
CONDITIONS = ("noise15", "noise10", "reverb", "speed090", "speed110", "codec")


def seed_for(clip_sha: str, condition: str, seed: int = 0) -> int:
    return int.from_bytes(hashlib.sha256(f"{clip_sha}|{condition}|{seed}".encode()).digest()[:8], "little")


def mixed_condition(clip_sha: str, seed: int = 0, conditions=CONDITIONS) -> str:
    return conditions[int.from_bytes(hashlib.sha256(f"{clip_sha}|mix|{seed}".encode()).digest()[:4], "little") % len(conditions)]


def _resample(x: np.ndarray, up: int, down: int) -> np.ndarray:
    from scipy.signal import resample_poly
    g = gcd(up, down)
    return resample_poly(x, up // g, down // g).astype(np.float32)


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def apply_condition(audio: np.ndarray, condition: str, rng: np.random.Generator) -> np.ndarray:
    """float32 mono 16 kHz in, float32 in [-1, 1] out."""
    x = np.asarray(audio, dtype=np.float32)
    if condition.startswith("noise"):
        snr_db = float(condition[5:])
        power = float(np.mean(x ** 2)) + 1e-12
        y = x + rng.normal(0.0, np.sqrt(power / 10 ** (snr_db / 10)), len(x)).astype(np.float32)
    elif condition == "reverb":
        rt60 = float(rng.uniform(0.25, 0.5))
        n = int(rt60 * SR)
        t = np.arange(n) / SR
        ir = (rng.normal(0.0, 0.2, n) * np.exp(-6.9 * t / rt60)).astype(np.float32)
        ir[0] = 1.0                                              # direct path
        from scipy.signal import fftconvolve
        y = fftconvolve(x, ir)[:len(x)].astype(np.float32)
        y *= (np.sqrt(np.mean(x ** 2)) + 1e-9) / (np.sqrt(np.mean(y ** 2)) + 1e-9)      # keep the loudness
    elif condition in ("speed090", "speed110"):
        y = _resample(x, 10, 9) if condition == "speed090" else _resample(x, 10, 11)
    elif condition == "codec":
        narrow = np.clip(_resample(x, 1, 2), -1.0, 1.0)         # 8 kHz sampling band-limits to 4 kHz
        mu = 255.0
        companded = np.sign(narrow) * np.log1p(mu * np.abs(narrow)) / np.log1p(mu)
        quantized = np.round((companded + 1.0) / 2.0 * 255.0) / 255.0 * 2.0 - 1.0
        expanded = np.sign(quantized) * ((1.0 + mu) ** np.abs(quantized) - 1.0) / mu
        y = _fit(_resample(expanded.astype(np.float32), 2, 1), len(x))
    else:
        raise ValueError(f"unknown condition: {condition}")
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def write_wav(path: Path, audio: np.ndarray) -> None:
    from scipy.io import wavfile
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), SR, (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16))


def build(rows, name: str, out_root: Path, *, seed: int = 0, conditions=CONDITIONS, per_condition: bool = True,
          mixed: bool = True, data_root: Path = DATA_ROOT, cache: HashCache | None = None, log=print) -> dict[str, Path]:
    """Render shifted audio and write manifests: one per condition (`per_condition`) and one `mixed` set where each
    clip has exactly one condition (clip order preserved). Returns the manifest paths by condition name."""
    from codes.zaic_asr.audio import load_audio
    out_root = Path(out_root)
    if out_root.resolve().is_relative_to(Path(data_root).resolve()):
        raise SystemExit("refusing to write shifted audio inside organizer data")
    cache = cache or HashCache()
    rows = list(rows)
    per_cond: dict[str, list[dict]] = {c: [] for c in conditions}
    mixed_rows: list[dict | None] = [None] * len(rows)
    for index, row in enumerate(rows):
        digest = cache.sha(row["audio"])
        chosen = mixed_condition(digest, seed, conditions)
        for cond in conditions:
            if not per_condition and not (mixed and cond == chosen):
                continue
            src = Path(row["audio"])
            target = out_root / name / cond / row["id"] / src.name
            if not target.is_file():
                rng = np.random.default_rng(seed_for(digest, cond, seed))
                write_wav(target, apply_condition(load_audio(src), cond, rng))
            new = {**row, "audio": str(target), "source_audio": str(src), "condition": cond}
            if per_condition:
                per_cond[cond].append(new)
            if mixed and cond == chosen:
                mixed_rows[index] = new
    manifests = {}
    if per_condition:
        for cond, out_rows in per_cond.items():
            manifests[cond] = out_root / f"{name}__{cond}.jsonl"
            write_jsonl(manifests[cond], out_rows)
            log(f"{cond:9s} {len(out_rows)} clips -> {manifests[cond]}")
    if mixed:
        manifests["mixed"] = out_root / f"{name}__mixed.jsonl"
        write_jsonl(manifests["mixed"], mixed_rows)
        log(f"{'mixed':9s} {len(mixed_rows)} clips -> {manifests['mixed']}")
    cache.save()
    return manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--name", required=True, help="set name, e.g. holdout or dev")
    parser.add_argument("--out-root", type=Path, default=R2 / "shifted")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed-only", action="store_true", help="render only the mixed set (one condition per clip)")
    args = parser.parse_args(argv)
    build(read_jsonl(args.manifest), args.name, args.out_root, seed=args.seed,
          per_condition=not args.mixed_only, mixed=True)


if __name__ == "__main__":
    main()
