"""Word error rate of an ASR model (hub id or local folder) on a manifest from prepare_data.py.

Uses the project's ASR library and WER metric (lowercase NFC, punctuation removed; digits vs spoken numbers count
as errors) and batches like the live path: one batch per sample, min(n_clips, 8).
Run from the repo root:
  python training_code/asr_finetune/eval_wer.py --model <folder or hub id> --manifest .runtime/asr-finetune/data/validation.jsonl --output reports/asr-ft-wer-validation.md
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from codes.asr_tools.metrics import _edits, normalize  # noqa: E402
from codes.zaic_asr import ASR, configure_determinism  # noqa: E402
from codes.zaic_asr.config import MODEL_ID  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MODEL_ID, help="local folder (fine-tuned) or hub id (pinned revision)")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Markdown report (must not exist)")
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--beams", type=int, default=1, help="beam search width; 1 = the library's greedy decoding")
    parser.add_argument("--no-repeat-ngram", type=int, default=0, help="forbid repeating n-grams of this size (0 = off)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_sample = {}
    for row in rows:
        by_sample.setdefault(row["id"], []).append(row)
    samples = list(by_sample.items())[:args.limit_samples]
    configure_determinism(0)
    asr = ASR(model_id=args.model, device=args.device, offline=True, memory_cache=False).warmup()
    if args.beams > 1 or args.no_repeat_ngram:     # decoding experiment on this instance only; the library is unchanged
        library_kwargs = asr._generate_kwargs

        def experimental_kwargs():
            kw = {**library_kwargs(), "num_beams": args.beams}
            if args.no_repeat_ngram:
                kw["no_repeat_ngram_size"] = args.no_repeat_ngram
            return kw
        asr._generate_kwargs = experimental_kwargs
    results = []
    for _, clips in samples:
        texts = asr.transcribe_many([c["audio"] for c in clips], batch_size=min(len(clips), 8))
        for clip, hyp in zip(clips, texts):
            ref, hyp_n = normalize(clip["text"]).split(), normalize(hyp).split()
            results.append({**clip, "asr": hyp, "edits": _edits(ref, hyp_n), "words": len(ref)})
    lines = [f"# WER check: `{args.model}`", "", f"Manifest: `{args.manifest}` ({len(samples)} samples, {len(results)} clips)",
             f"Decoding: beams {args.beams}, no-repeat-ngram {args.no_repeat_ngram or 'off'}", "",
             "| Audio | Clips | Edits / words | WER |", "|---|---:|---:|---:|"]
    for label, kind in (("Request", "request"), ("History", "history"), ("All", None)):
        sel = [r for r in results if kind is None or r["kind"] == kind]
        e, w = sum(r["edits"] for r in sel), sum(r["words"] for r in sel)
        lines.append(f"| {label} | {len(sel)} | {e} / {w} | {e / max(1, w):.2%} |")
    lines += ["", "## Worst 30 clips", "", "| Sample | Clip | Edits | Gold | ASR |", "|---|---|---:|---|---|"]
    for r in sorted(results, key=lambda r: -r["edits"] / max(1, r["words"]))[:30]:
        lines.append(f"| {r['id']} | {r['kind']} {r['turn_index'] if r['turn_index'] is not None else ''} | {r['edits']} | "
                     f"{' '.join(r['text'].split())} | {' '.join(r['asr'].split())} |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    total = sum(r["edits"] for r in results) / max(1, sum(r["words"] for r in results))
    print(f"WER {total:.2%} over {len(results)} clips; wrote {args.output}")


if __name__ == "__main__":
    main()
