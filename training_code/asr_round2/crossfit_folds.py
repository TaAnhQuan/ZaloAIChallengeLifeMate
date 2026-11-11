"""Split the training samples into 3 cross-fit folds, keeping audio-connected samples together (reuses the project's splitter).

A sample that shares an audio file with another sample goes to the same fold, so a fold model never hears the audio it
is later asked to transcribe. Groups are ordered by a hash of their smallest id and handed to the currently smallest
fold (deterministic and balanced by clip count).
  python -m training_code.asr_round2.crossfit_folds --out-dir .runtime/asr-finetune/round2/crossfit
Writes fold{k}_train.jsonl (the other two folds), fold{k}_heldout.jsonl (fold k) and folds.json. Rows carry a `fold` field.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.agent.audio_inputs import make_audio_jobs  # noqa: E402
from codes.evaluation.splits import audio_components  # noqa: E402
from training_code.asr_round2.common import DATA_ROOT, R1_DATA, R2, load_gold_records, read_jsonl, sha256_file, write_json, write_jsonl  # noqa: E402

FOLDS = 3


def assign_folds(groups: list[list[str]], clips_per_sample: dict[str, int], folds: int = FOLDS) -> dict[str, int]:
    """sample id -> fold. Deterministic: groups sorted by sha256(smallest id), each to the fold with the fewest clips."""
    order = sorted(groups, key=lambda g: hashlib.sha256(min(g).encode()).hexdigest())
    load = [0] * folds
    fold_of = {}
    for group in order:
        k = min(range(folds), key=lambda f: (load[f], f))
        for sid in group:
            fold_of[sid] = k
        load[k] += sum(clips_per_sample[sid] for sid in group)
    return fold_of


def build(train_manifest: Path, out_dir: Path, data_root=DATA_ROOT, folds: int = FOLDS) -> dict:
    rows = read_jsonl(train_manifest)
    ids = sorted({r["id"] for r in rows})
    records_by_id = load_gold_records(data_root)
    records = [records_by_id[i] for i in sorted(ids)]
    # audio_components expects the dataset order of the records it is given
    jobs = make_audio_jobs(records, data_root=data_root, split="train")
    groups, _ = audio_components(records, jobs)
    clips = {sid: sum(1 for r in rows if r["id"] == sid) for sid in ids}
    fold_of = assign_folds(groups, clips, folds)
    out_dir = Path(out_dir)
    summary = {"source": str(train_manifest), "source_sha256": sha256_file(train_manifest), "folds": folds,
               "samples": len(ids), "clips": len(rows), "audio_groups": len(groups),
               "multi_sample_groups": sum(len(g) > 1 for g in groups), "per_fold": {}}
    tagged = [{**r, "fold": fold_of[r["id"]]} for r in rows]
    for k in range(folds):
        held = [r for r in tagged if r["fold"] == k]
        train = [r for r in tagged if r["fold"] != k]
        write_jsonl(out_dir / f"fold{k}_train.jsonl", train)
        write_jsonl(out_dir / f"fold{k}_heldout.jsonl", held)
        summary["per_fold"][str(k)] = {"samples": len({r["id"] for r in held}), "clips": len(held),
                                       "request_clips": sum(r["kind"] == "request" for r in held),
                                       "train_clips": len(train)}
    write_json(out_dir / "folds.json", {**summary, "fold_of": fold_of})
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-manifest", type=Path, default=R1_DATA / "train.jsonl")
    parser.add_argument("--out-dir", type=Path, default=R2 / "crossfit")
    parser.add_argument("--folds", type=int, default=FOLDS)
    args = parser.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("choose a new or empty --out-dir (folds are never overwritten)")
    print(build(args.train_manifest, args.out_dir, folds=args.folds))


if __name__ == "__main__":
    main()
