"""Where do the remaining ASR errors come from? Per-token error breakdown on a manifest from prepare_data.py.

Each reference word is aligned to the hypothesis (edit-distance backtrace) and put in a class:
  english  - ASCII word that is not a valid Vietnamese syllable (remind, sprint, Rooftop, Zalo, ok, ...)
  digit    - contains a digit (42, VTV1, 8)
  number   - spoken number word (mười, bảy, ...), which the gold text sometimes writes as digits
  other    - ordinary Vietnamese word
Insertions are counted separately. Also reports WER on clips with and without English words.
Use the hold-out, not validation, when deciding what to change:
  python training_code/asr_finetune/error_breakdown.py --model <folder> --manifest .runtime/asr-finetune/data/holdout.jsonl --output reports/asr-breakdown-run1-holdout.md
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from codes.asr_tools.metrics import normalize  # noqa: E402
from codes.zaic_asr import ASR, configure_determinism  # noqa: E402

ONSETS = "ngh|ng|nh|ch|th|tr|ph|kh|gh|gi|qu|b|c|d|đ|g|h|k|l|m|n|p|r|s|t|v|x"
CODAS = "ng|nh|ch|c|m|n|p|t"
VIET_SYLLABLE = re.compile(rf"^(?:{ONSETS})?[aeiouyàáâãèéêìíòóôõùúýăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]+(?:{CODAS})?$")
NUMBER_WORDS = {"không", "một", "hai", "ba", "bốn", "tư", "năm", "lăm", "sáu", "bảy", "tám", "chín", "mười", "mươi",
                "trăm", "nghìn", "ngàn", "triệu", "tỷ", "rưỡi", "linh", "lẻ"}


def classify(word):
    if any(ch.isdigit() for ch in word):
        return "digit"
    if word in NUMBER_WORDS:
        return "number"
    ascii_word = unicodedata.normalize("NFD", word)
    if word.isascii() and word.isalpha() and not VIET_SYLLABLE.match(word):
        return "english"
    if word.isascii() and len(word) >= 2 and any(c in "fjwz" for c in word):
        return "english"
    return "other"


def align(ref, hyp):
    """Return (per-ref-token ok flags, insertions) from an edit-distance backtrace."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ok, ins, i, j = [False] * n, 0, n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ok[i - 1] = ref[i - 1] == hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            ins += 1
            j -= 1
    return ok, ins


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_sample = {}
    for row in rows:
        by_sample.setdefault(row["id"], []).append(row)
    configure_determinism(0)
    asr = ASR(model_id=args.model, device=args.device, offline=True, memory_cache=False).warmup()

    stats = {k: [0, 0] for k in ("english", "digit", "number", "other")}   # [words, wrong]
    inserted, clip_eng, clip_plain = 0, [0, 0, 0], [0, 0, 0]               # [clips, edits-ish wrong, words]
    english_misses = {}
    for clips in by_sample.values():
        texts = asr.transcribe_many([c["audio"] for c in clips], batch_size=min(len(clips), 8))
        for clip, hyp in zip(clips, texts):
            ref, hyp_n = normalize(clip["text"]).split(), normalize(hyp).split()
            ok, ins = align(ref, hyp_n)
            inserted += ins
            has_english = False
            wrong = ins
            for word, good in zip(ref, ok):
                kind = classify(word)
                stats[kind][0] += 1
                stats[kind][1] += not good
                wrong += not good
                if kind == "english":
                    has_english = True
                    if not good:
                        english_misses[word] = english_misses.get(word, 0) + 1
            bucket = clip_eng if has_english else clip_plain
            bucket[0] += 1
            bucket[1] += wrong
            bucket[2] += len(ref)

    total_words = sum(v[0] for v in stats.values())
    total_wrong = sum(v[1] for v in stats.values()) + inserted
    lines = [f"# Error breakdown: `{args.model}`", "", f"Manifest: `{args.manifest}`", "",
             "| Word class | Reference words | Share of words | Wrong (missed or replaced) | Error rate | Share of all errors |",
             "|---|---:|---:|---:|---:|---:|"]
    for kind, (words, wrong) in stats.items():
        lines.append(f"| {kind} | {words} | {words / total_words:.1%} | {wrong} | {wrong / max(1, words):.1%} | "
                     f"{wrong / max(1, total_wrong):.1%} |")
    lines.append(f"| inserted extra words | - | - | {inserted} | - | {inserted / max(1, total_wrong):.1%} |")
    lines += ["", "| Clips | Count | Errors / words | WER |", "|---|---:|---:|---:|"]
    for label, b in (("with an English word", clip_eng), ("Vietnamese only", clip_plain)):
        lines.append(f"| {label} | {b[0]} | {b[1]} / {b[2]} | {b[1] / max(1, b[2]):.1%} |")
    lines += ["", "## English words most often missed", "", "| Word | Missed |", "|---|---:|"]
    for word, count in sorted(english_misses.items(), key=lambda kv: -kv[1])[:30]:
        lines.append(f"| {word} | {count} |")
    lines += ["", "The English test is a heuristic (ASCII word that is not a Vietnamese syllable); check the table above by eye."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
