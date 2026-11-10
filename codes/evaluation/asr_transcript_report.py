"""Train-only ASR check: write a Markdown file with, for every clip, the gold text next to the ASR transcript.

Input is a verified recognition run made by `codes.agent.prepare_asr` (the ASR itself runs there). Gold text is read
only for this report and never reaches inference. Raw ASR text is shown unchanged. WER uses the project metric
(lowercase NFC, punctuation removed, whitespace tokens), so digits versus spoken numbers count as errors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from codes.agent.recognition import ROOT, load_recognition, selected_inputs
from codes.asr_tools.metrics import _edits, normalize


def cell(text: str) -> str:
    return " ".join(str(text).replace("|", "\\|").split())


def clip_rows(records, rows):
    out = []
    for record, row in zip(records, rows):
        for clip in row["clips"]:
            ref_record = record if clip["kind"] == "request" else record["history"][clip["turn_index"]]
            ref, hyp = normalize(ref_record["audio_text"]).split(), normalize(clip["text"]).split()
            edits = _edits(ref, hyp)
            out.append({"id": record["id"], "kind": clip["kind"], "turn": clip["turn_index"],
                        "gold": ref_record["audio_text"], "asr": clip["text"],
                        "words": len(ref), "edits": edits, "wer": edits / max(1, len(ref)),
                        "exact": ref == hyp})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recognition-run", type=Path, required=True, help="output folder of codes.agent.prepare_asr")
    parser.add_argument("--ids-file", type=Path, required=True, help="same ids file the recognition run used")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True, help="Markdown file to write (must not exist)")
    parser.add_argument("--worst", type=int, default=40, help="how many worst clips to list first")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output file name; reports are not overwritten")
    _, rows, provenance = load_recognition(args.recognition_run, data_root=args.data_root, split="train",
                                          ids_file=args.ids_file)
    records, _, _ = selected_inputs(args.data_root, "train", args.ids_file)
    clips = clip_rows(records, rows)

    def block(kind):
        sel = [c for c in clips if kind is None or c["kind"] == kind]
        e, w = sum(c["edits"] for c in sel), sum(c["words"] for c in sel)
        return len(sel), e, w, e / max(1, w), sum(c["exact"] for c in sel)

    asr = provenance.get("asr", {}) if isinstance(provenance, dict) else {}
    lines = ["# ASR transcript check (train data)", "",
             f"- Recognition run: `{args.recognition_run}`",
             f"- Model: `{asr.get('model_id', '?')}`, revision `{asr.get('revision', '?')}`",
             f"- Clips: {len(clips)} from {len(records)} samples", "",
             "| Audio | Clips | Word edits / reference words | WER | Exactly right |", "|---|---:|---:|---:|---:|"]
    for label, kind in (("Current request", "request"), ("History (user turns)", "history"), ("All", None)):
        n, e, w, wer, ex = block(kind)
        lines.append(f"| {label} | {n} | {e} / {w} | {wer:.2%} | {ex} ({ex / max(1, n):.1%}) |")
    lines += ["", "WER counts digits versus spoken numbers as errors. Gold text is `audio_text` from the training data.", "",
              f"## Worst {args.worst} clips", "", "| # | Sample | Clip | WER | Gold | ASR |", "|---:|---|---|---:|---|---|"]
    for i, c in enumerate(sorted(clips, key=lambda c: (-c["wer"], c["id"]))[:args.worst], 1):
        lines.append(f"| {i} | {c['id']} | {c['kind']}{'' if c['turn'] is None else ' ' + str(c['turn'])} | "
                     f"{c['wer']:.0%} | {cell(c['gold'])} | {cell(c['asr'])} |")
    lines += ["", "## All clips (dataset order)", "", "| Sample | Clip | WER | Gold | ASR |", "|---|---|---:|---|---|"]
    for c in clips:
        lines.append(f"| {c['id']} | {c['kind']}{'' if c['turn'] is None else ' ' + str(c['turn'])} | {c['wer']:.0%} | "
                     f"{cell(c['gold'])} | {cell(c['asr'])} |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({len(clips)} clips)")


if __name__ == "__main__":
    main()
