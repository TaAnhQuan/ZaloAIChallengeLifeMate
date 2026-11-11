"""Train-only ASR diagnostics after verification; references never enter inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from codes.agent.recognition import ROOT, load_recognition, selected_inputs
from codes.asr_tools.metrics import _edits, normalize


def recognition_metrics(records, rows):
    if [r["id"] for r in records] != [r["id"] for r in rows] or not records:
        raise ValueError("diagnostic record/recognition coverage differs")
    totals = {kind: {"clips": 0, "word_edits": 0, "reference_words": 0, "normalized_exact": 0}
              for kind in ("request", "history")}
    for record, row in zip(records, rows):
        for clip in row["clips"]:
            reference = record if clip["kind"] == "request" else record["history"][clip["turn_index"]]
            ref, hyp = normalize(reference["audio_text"]).split(), normalize(clip["text"]).split()
            total = totals[clip["kind"]]
            total["clips"] += 1
            total["word_edits"] += _edits(ref, hyp)
            total["reference_words"] += len(ref)
            total["normalized_exact"] += ref == hyp
    totals["all"] = {key: sum(t[key] for t in totals.values()) for key in totals["request"]}
    for total in totals.values():
        total["corpus_wer"] = total["word_edits"] / max(1, total["reference_words"])
        total["normalized_exact_rate"] = total["normalized_exact"] / max(1, total["clips"])
    times = [r["asr_seconds"] for r in rows]
    return {"n_samples": len(rows), "recognition": totals, "asr_seconds_median": statistics.median(times),
            "asr_seconds_max": max(times), "asr_seconds_sum": sum(times),
            "metric": "word edit distance / reference words; lowercase NFC, punctuation removed, whitespace tokens",
            "limitation": "train-only recognition diagnostic; not agent accuracy or target-hardware latency"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recognition-run", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or output.is_relative_to(args.data_root.resolve()):
        parser.error("choose a fresh output directory outside organizer data")
    _, rows, provenance = load_recognition(args.recognition_run, data_root=args.data_root,
                                          split="train", ids_file=args.ids_file)
    records, _, _ = selected_inputs(args.data_root, "train", args.ids_file)
    summary = {**recognition_metrics(records, rows), "provenance": provenance}
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"n_samples": len(rows), "recognition": summary["recognition"]}, indent=2))


if __name__ == "__main__":
    main()
