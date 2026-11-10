"""Are two decodes of the same clips identical? Compares two hypothesis files clip by clip and reports timing.
  python -m training_code.asr_round2.determinism_check --a hyp1.jsonl --b hyp2.jsonl --output report.md
Exit code 3 when any transcript differs.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import clip_key, read_hyp  # noqa: E402


def compare(a_rows, b_rows) -> dict:
    a, b = {clip_key(r): r for r in a_rows}, {clip_key(r): r for r in b_rows}
    if set(a) != set(b):
        raise ValueError("the two files cover different clips")
    different = [k for k in a if a[k]["hyp"] != b[k]["hyp"]]
    seconds = {}
    for name, rows in (("a", a_rows), ("b", b_rows)):
        per_sample = {r["id"]: r["sample_seconds"] for r in rows if r.get("sample_seconds") is not None}
        seconds[name] = ({"mean": statistics.mean(per_sample.values()), "max": max(per_sample.values()),
                          "samples": len(per_sample)} if per_sample else None)
    return {"clips": len(a), "identical": len(a) - len(different), "different": different, "seconds": seconds}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = compare(read_hyp(args.a), read_hyp(args.b))
    lines = ["# Determinism check", "", f"- run A: `{args.a}`", f"- run B: `{args.b}`", "",
             f"- clips {result['clips']}: identical **{result['identical']}**, different **{len(result['different'])}**"]
    for name, s in result["seconds"].items():
        if s:
            lines.append(f"- run {name.upper()}: ASR time per sample mean {s['mean']:.2f} s, max {s['max']:.2f} s ({s['samples']} samples)")
    if result["different"]:
        lines += ["", "Differing clips: " + ", ".join(f"{k[0]}/{k[1]}/{k[2]}" for k in result["different"][:20])]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 3 if result["different"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
