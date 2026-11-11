"""Write a small ids file (train or public_test) that `codes.agent.prepare_asr` accepts, for quick ASR spot checks.

Examples:
  python -m codes.evaluation.make_ids_file --count 30 --seed 0 --output reports/ids-asr-check-30.json
  python -m codes.evaluation.make_ids_file --ids train_0006 train_0016 --output reports/ids-two.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from codes.agent.audio_inputs import sha

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split", choices=("train", "public_test"), default="train")
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+")
    group.add_argument("--count", type=int, help="random sample of this many ids")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a new output file name")
    source = args.data_root / args.split / f"{args.split}.jsonl"
    catalog = args.data_root / args.split / f"{args.split}_tools_catalog.json"
    all_ids = [json.loads(line)["id"] for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.ids:
        unknown = sorted(set(args.ids) - set(all_ids))
        if unknown:
            parser.error(f"unknown ids: {unknown[:5]}")
        ids = list(dict.fromkeys(args.ids))
    else:
        ids = sorted(random.Random(args.seed).sample(all_ids, min(args.count, len(all_ids))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"source_split": args.split, "dataset_sha256": sha(source),
                                       "catalog_sha256": sha(catalog), "ids": ids}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} with {len(ids)} ids")


if __name__ == "__main__":
    main()
