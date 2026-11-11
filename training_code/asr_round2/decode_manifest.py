"""Decode every clip of a manifest and save per-clip hypotheses (resumable).

1-best goes through the project's ASR library exactly like round 1 (`eval_wer.py`): one batch per sample, min(n, 8),
beam search width --beams. With --nbest N the same clips are also decoded with `model.generate(num_return_sequences=N)`
and the N candidates plus their scores are stored; the report shows how often candidate 0 equals the pipeline 1-best.
Re-running the same command continues where it stopped (finished samples are skipped).
  python -m training_code.asr_round2.decode_manifest --model <folder> --manifest <file.jsonl> --output <hyp.jsonl> [--beams 5] [--nbest 5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import OutputLock, clip_key, read_hyp, read_jsonl, write_run_meta  # noqa: E402
from training_code.asr_round2.validation_looks import guard_decode  # noqa: E402


def patch_beams(asr, beams: int) -> None:
    """Decoding experiment on this ASR instance only; the library itself stays greedy."""
    if beams != 1:
        library_kwargs = asr._generate_kwargs
        asr._generate_kwargs = lambda: {**library_kwargs(), "num_beams": beams}


def nbest_generate(asr, paths, n: int, beams: int):
    """Top-n candidates (text, sequence score) per clip, from the already loaded pipeline model."""
    import torch
    from transformers.generation.utils import GenerationMixin
    from codes.zaic_asr.audio import SAMPLE_RATE, load_audio
    pipe = asr._pipe
    model, extractor, tokenizer = pipe.model, pipe.feature_extractor, pipe.tokenizer
    feats = extractor([load_audio(p) for p in paths], sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    # Whisper's own generate() returns the single best beam n times, so call the generic beam search directly with the
    # same prompt the pipeline uses: <|startoftranscript|><|vi|><|transcribe|><|notimestamps|>.
    prompt = tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", "<|vi|>", "<|transcribe|>", "<|notimestamps|>"])
    decoder_ids = torch.tensor([prompt] * len(paths), device=model.device)
    with torch.no_grad():
        out = GenerationMixin.generate(model, input_features=feats.to(model.device, model.dtype),
                                       decoder_input_ids=decoder_ids, num_beams=max(beams, n), num_return_sequences=n,
                                       do_sample=False, forced_decoder_ids=None, max_new_tokens=200,
                                       return_dict_in_generate=True, output_scores=True)
    texts = [t.strip() for t in tokenizer.batch_decode(out.sequences, skip_special_tokens=True)]
    scores = [float(s) for s in out.sequences_scores.cpu()]
    return [[(texts[i * n + k], scores[i * n + k]) for k in range(n)] for i in range(len(paths))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="merged model folder")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="hypotheses JSONL (appended; resumes if it exists)")
    parser.add_argument("--beams", type=int, default=5)
    parser.add_argument("--nbest", type=int, default=0, help="also store this many candidates per clip")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit-samples", type=int, default=None)
    args = parser.parse_args(argv)
    if args.beams < 1 or args.nbest < 0:
        parser.error("--beams must be >= 1 and --nbest >= 0")
    with OutputLock(args.output):                      # a second decoder on the same output would duplicate rows
        run(args)


def run(args):
    started = time.time()
    rows = read_jsonl(args.manifest)
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["id"], []).append(row)
    samples = list(groups.items())[:args.limit_samples]
    # Decoding validation clips with a candidate model uses one of the 3 allowed looks (a resumed run reuses its look).
    guard_decode([sid for sid, _ in samples], f"decode_manifest -> {args.output.name}", str(args.output.resolve()))
    done = {clip_key(r) for r in read_hyp(args.output)} if args.output.is_file() else set()

    from codes.zaic_asr import ASR, configure_determinism
    configure_determinism(0)
    asr = ASR(model_id=args.model, device=args.device, offline=True, memory_cache=False).warmup()
    patch_beams(asr, args.beams)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with args.output.open("a", encoding="utf-8") as sink:
        for index, (sid, clips) in enumerate(samples, 1):
            todo = [c for c in clips if clip_key(c) not in done]
            if not todo:
                skipped += 1
                continue
            paths = [c["audio"] for c in clips]
            t0 = time.monotonic()
            texts = asr.transcribe_many(paths, batch_size=min(len(paths), 8))
            seconds = time.monotonic() - t0
            candidates = nbest_generate(asr, paths, args.nbest, args.beams) if args.nbest else None
            for k, (clip, hyp) in enumerate(zip(clips, texts)):
                if clip_key(clip) in done:
                    continue
                row = {"id": clip["id"], "kind": clip["kind"], "turn_index": clip.get("turn_index"), "audio": clip["audio"],
                       "ref": clip["text"], "hyp": hyp, "sample_seconds": round(seconds, 3), "sample_clips": len(clips)}
                for extra in ("condition", "source_audio"):
                    if extra in clip:
                        row[extra] = clip[extra]
                if candidates:
                    row["nbest"] = [c[0] for c in candidates[k]]
                    row["nbest_scores"] = [round(c[1], 5) for c in candidates[k]]
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
            sink.flush()
            print(f"[{index}/{len(samples)}] {sid}: {len(clips)} clips, {seconds:.2f}s", flush=True)
    write_run_meta(args.output.with_suffix(".meta.json"), {"model": args.model, "manifest": str(args.manifest),
                   "beams": args.beams, "nbest": args.nbest, "limit_samples": args.limit_samples},
                   seed=0, started=started, extra={"clips_written": written, "samples_skipped_resume": skipped})
    print(f"Done: {written} clips written, {skipped} samples already done -> {args.output}")


if __name__ == "__main__":
    main()
