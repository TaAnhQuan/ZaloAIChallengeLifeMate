"""Build ASR fine-tuning manifests from the frozen training pool (never the validation split).

Writes three JSONL files under --out-dir (default .runtime/asr-finetune/data):
  train.jsonl       clips of the pool samples that are not held out
  holdout.jsonl     clips of --holdout pool samples, for early stopping / loss monitoring (never validation)
  validation.jsonl  the 651 clips of the frozen validation split, ONLY for the final WER check
Each row: {"id", "kind" (request|history), "turn_index", "audio" (absolute path), "text" (gold audio_text)}.
Run from the repo root: python training_code/asr_finetune/prepare_data.py
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clips(record, data_root):
    base = data_root / "train"
    yield {"id": record["id"], "kind": "request", "turn_index": None,
           "audio": str(base / record["audio"]), "text": record["audio_text"]}
    for index, turn in enumerate(record["history"]):
        if turn.get("role") == "user":
            yield {"id": record["id"], "kind": "history", "turn_index": index,
                   "audio": str(base / turn["audio"]), "text": turn["audio_text"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".runtime/asr-finetune/data")
    parser.add_argument("--holdout", type=int, default=100, help="pool samples kept out of training")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error(f"{args.out_dir} is not empty; choose a new --out-dir")
    records = {}
    for line in (args.data_root / "train/train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            records[record["id"]] = record
    pool = json.loads((ROOT / "splits/train_ids.json").read_text(encoding="utf-8"))["ids"]
    validation = json.loads((ROOT / "splits/val_ids.json").read_text(encoding="utf-8"))["ids"]
    if set(pool) & set(validation):
        raise SystemExit("training pool overlaps the validation split; refusing to continue")
    held = set(random.Random(args.seed).sample(sorted(pool), args.holdout))
    sets = {"train": [i for i in pool if i not in held], "holdout": sorted(held), "validation": validation}
    rows = {name: [c for i in ids for c in clips(records[i], args.data_root)] for name, ids in sets.items()}
    missing = [r["audio"] for rs in rows.values() for r in rs if not Path(r["audio"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} audio files missing, e.g. {missing[0]}")
    train_hashes = {sha(r["audio"]) for r in rows["train"] + rows["holdout"]}
    leaked = [r["audio"] for r in rows["validation"] if sha(r["audio"]) in train_hashes]
    if leaked:
        raise SystemExit(f"{len(leaked)} validation clips have identical audio in the training pool, e.g. {leaked[0]}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rs in rows.items():
        with (args.out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rs:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name:11s} {len(sets[name]):5d} samples {len(rs):5d} clips")
    print(f"Wrote manifests to {args.out_dir}; no validation audio is in the training data")


if __name__ == "__main__":
    main()
