"""Paired per-case bootstrap between two scored agent runs (2,000 resamples, seed 0 by default).

Each run is a folder `.../report` made by codes.evaluation.benchmark_report (it contains score/samples.jsonl) or the
samples.jsonl itself. Score per case is `sample_score`; the output is in points of the 0-100 local score.
  python -m training_code.asr_round2.paired_bootstrap --new <report dir> --base <report dir>
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def load_scores(path) -> dict[str, float]:
    path = Path(path)
    if path.is_dir():
        for candidate in (path / "score" / "samples.jsonl", path / "samples.jsonl"):
            if candidate.is_file():
                path = candidate
                break
        else:
            raise FileNotFoundError(f"no score/samples.jsonl under {path}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: float(r["sample_score"]) for r in rows}


def paired_bootstrap(new: dict[str, float], base: dict[str, float], *, resamples: int = 2000, seed: int = 0) -> dict:
    if set(new) != set(base):
        raise ValueError("the two runs do not cover the same cases")
    ids = sorted(new)
    diffs = [100.0 * (new[i] - base[i]) for i in ids]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo, hi = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    return {"n": n, "new_score": 100.0 * sum(new.values()) / n, "base_score": 100.0 * sum(base.values()) / n,
            "mean_diff": sum(diffs) / n, "ci95": [lo, hi],
            "better": sum(d > 1e-9 for d in diffs), "worse": sum(d < -1e-9 for d in diffs),
            "tied": sum(abs(d) <= 1e-9 for d in diffs), "resamples": resamples, "seed": seed}


def format_result(r: dict) -> str:
    return (f"new {r['new_score']:.2f} vs base {r['base_score']:.2f}: diff {r['mean_diff']:+.2f} "
            f"(95% interval {r['ci95'][0]:+.2f} to {r['ci95'][1]:+.2f}); better {r['better']}, worse {r['worse']}, "
            f"tied {r['tied']} of {r['n']} cases")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    print(format_result(paired_bootstrap(load_scores(args.new), load_scores(args.base),
                                         resamples=args.resamples, seed=args.seed)))


if __name__ == "__main__":
    main()
