"""Which critical tokens does the ASR get wrong? Error rate per token class and the most common confusions (CPU only).
  python -m training_code.asr_round2.critical_breakdown --hyp <hyp.jsonl> [--hyp ...] --output <file.md>
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.asr_tools.asr_metrics import DIGIT_WORDS, alignment, canonical_tokens, critical_mask  # noqa: E402
from training_code.asr_round2.common import read_hyp  # noqa: E402

CLASSES = {
    "digit words (không..chín)": set(DIGIT_WORDS),
    "tens, hundreds, linh (mười mươi trăm linh)": {"mười", "mươi", "trăm", "linh"},
    "scale and money (nghìn triệu tỷ đồng)": {"nghìn", "triệu", "tỷ", "đồng"},
    "clock (giờ phút kém rưỡi)": {"giờ", "phút", "kém", "rưỡi"},
    "weekday (thứ chủ nhật)": {"thứ", "chủ", "nhật"},
}


def classify(token: str) -> str:
    for name, words in CLASSES.items():
        if token in words:
            return name
    return "digits left in text (ids, brands)"


def breakdown(rows):
    total, wrong = collections.Counter(), collections.Counter()
    confusions = collections.Counter()
    for row in rows:
        ref, hyp = canonical_tokens(row["ref"]), canonical_tokens(row["hyp"])
        mask = critical_mask(ref)
        for op, i, j in alignment(ref, hyp):
            if i is None or not mask[i]:
                continue
            cls = classify(ref[i])
            total[cls] += 1
            if op != "ok":
                wrong[cls] += 1
                confusions[(ref[i], hyp[j] if j is not None else "(missing)")] += 1
    return total, wrong, confusions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hyp", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [r for h in args.hyp for r in read_hyp(h)]
    total, wrong, confusions = breakdown(rows)
    lines = [f"# Critical-token errors by class ({len(rows)} clips from {', '.join(h.name for h in args.hyp)})", "",
             "| Class | Reference tokens | Wrong | Error rate |", "|---|---:|---:|---:|"]
    for cls in sorted(total, key=lambda c: -total[c]):
        lines.append(f"| {cls} | {total[cls]} | {wrong[cls]} | {100 * wrong[cls] / total[cls]:.1f}% |")
    lines += ["", "## Most common confusions (reference -> ASR)", "", "| Reference | ASR | Count |", "|---|---|---:|"]
    lines += [f"| {r} | {h} | {n} |" for (r, h), n in confusions.most_common(20)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
