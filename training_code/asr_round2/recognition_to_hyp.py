"""Turn a verified recognition run (prepare_asr output) into a hypothesis file that `score_hyp.py` can score.

Lets ONE decode of the validation clips serve both the ASR metrics and the end-to-end agent run (saving validation looks).
Gold text is attached from data/train for scoring only. Train split only.
  python -m training_code.asr_round2.recognition_to_hyp --recognition-run reports/validation-asr-final --output <hyp.jsonl>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import load_gold_records, read_jsonl, write_jsonl  # noqa: E402


def convert(recognized: Path, records: dict) -> list[dict]:
    out = []
    for row in read_jsonl(recognized):
        record = records[row["id"]]
        for clip in row["clips"]:
            turn = clip.get("turn_index")
            ref = record["audio_text"] if turn is None else record["history"][turn]["audio_text"]
            out.append({"id": row["id"], "kind": clip["kind"], "turn_index": turn, "audio": clip["audio"], "ref": ref,
                        "hyp": clip["text"], "sample_seconds": row.get("asr_seconds"), "sample_clips": len(row["clips"])})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recognition-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output file")
    rows = convert(args.recognition_run / "asr" / "recognized.jsonl", load_gold_records())
    write_jsonl(args.output, rows)
    print(f"wrote {len(rows)} clips to {args.output}")


if __name__ == "__main__":
    main()
