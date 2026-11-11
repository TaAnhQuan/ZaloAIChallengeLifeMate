"""Split guard: a training manifest must share nothing with the frozen splits. Fails loudly.

Checks, for every row of the manifest(s):
  * the sample is in the training pool (splits/train_ids.json);
  * the sample id is not validation, reserved/development, or (unless --allow-holdout) holdout;
  * the audio file lives under data/train (public_test audio can never enter);
  * the audio sha256 equals no validation / reserved / holdout audio (catches renamed copies and shared audio);
  * no duplicate rows. With --exclude-fold N it also checks that fold N shares no sample and no audio with the other folds.
Run:  python -m training_code.asr_round2.split_guard --manifest <file.jsonl> [--allow-holdout]
Every training script calls `SplitGuard().assert_clean(rows)` before it builds a trainer.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):                           # run as a script: make the repo importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import (DATA_ROOT, R1_DATA, R2, SPLITS_DIR, HashCache, load_gold_records,  # noqa: E402
                                              read_json, read_jsonl)


def _clips(record: dict, base: Path):
    yield "request", None, base / record["audio"]
    for index, turn in enumerate(record.get("history", [])):
        if turn.get("role") == "user":
            yield "history", index, base / turn["audio"]


class SplitGuard:
    def __init__(self, data_root=DATA_ROOT, splits_dir=SPLITS_DIR, holdout_manifest=R1_DATA / "holdout.jsonl",
                 cache_path=R2 / "audio_sha_cache.json"):
        self.data_root, self.splits_dir = Path(data_root), Path(splits_dir)
        self.holdout_manifest = Path(holdout_manifest)
        self.cache = HashCache(cache_path)
        self.base = self.data_root / "train"
        self._records = None

    # ------------------------------------------------------------------ sources
    @property
    def records(self) -> dict:
        if self._records is None:
            self._records = load_gold_records(self.data_root)
        return self._records

    def _ids(self, name: str) -> set[str]:
        return set(read_json(self.splits_dir / name)["ids"])

    def pool_ids(self) -> set[str]:
        return self._ids("train_ids.json")

    def validation_ids(self) -> set[str]:
        return self._ids("val_ids.json")

    def reserved_ids(self) -> set[str]:
        return self._ids("development_ids.json")

    def holdout_ids(self) -> set[str]:
        return {r["id"] for r in read_jsonl(self.holdout_manifest)}

    def forbidden_audio(self, allow_holdout: bool) -> dict[str, str]:
        """sha256 -> 'id kind' for every validation, reserved and (unless allowed) holdout clip."""
        ids = self.validation_ids() | self.reserved_ids() | (set() if allow_holdout else self.holdout_ids())
        hashes = {}
        for sid in sorted(ids):
            for kind, _, path in _clips(self.records[sid], self.base):
                if path.is_file():
                    hashes[self.cache.sha(path)] = f"{sid} {kind}"
        return hashes

    # ------------------------------------------------------------------ checks
    def check(self, rows, *, allow_holdout: bool = False) -> dict[str, list[str]]:
        rows = list(rows)
        pool, val, res = self.pool_ids(), self.validation_ids(), self.reserved_ids()
        hold = set() if allow_holdout else self.holdout_ids()
        base = self.base.resolve()
        errors: dict[str, list[str]] = {k: [] for k in
                                        ("not_in_pool", "validation_id", "reserved_id", "holdout_id", "outside_data_train",
                                         "missing_audio", "forbidden_audio_hash", "duplicate_rows")}
        forbidden = self.forbidden_audio(allow_holdout)
        seen = set()
        for row in rows:
            sid, tag = row["id"], f'{row["id"]} {row["kind"]} {row.get("turn_index")}'
            key = (sid, row["kind"], row.get("turn_index"))
            if key in seen:
                errors["duplicate_rows"].append(tag)
            seen.add(key)
            if sid not in pool:
                errors["not_in_pool"].append(tag)
            if sid in val:
                errors["validation_id"].append(tag)
            if sid in res:
                errors["reserved_id"].append(tag)
            if sid in hold:
                errors["holdout_id"].append(tag)
            path = Path(row["audio"])
            try:
                inside = path.resolve().is_relative_to(base)
            except OSError:
                inside = False
            if not inside:
                errors["outside_data_train"].append(f"{tag}: {path}")
            if not path.is_file():
                errors["missing_audio"].append(f"{tag}: {path}")
                continue
            digest = self.cache.sha(path)
            if digest in forbidden:
                errors["forbidden_audio_hash"].append(f"{tag} equals audio of {forbidden[digest]}")
        self.cache.save()
        return {k: v for k, v in errors.items() if v}

    def check_folds(self, rows, dev_fold: int) -> dict[str, list[str]]:
        """The dev fold must share no sample id and no audio hash with the training folds."""
        rows = [r for r in rows if "fold" in r]
        dev = [r for r in rows if r["fold"] == dev_fold]
        train = [r for r in rows if r["fold"] != dev_fold]
        errors: dict[str, list[str]] = {}
        shared_ids = sorted({r["id"] for r in dev} & {r["id"] for r in train})
        if shared_ids:
            errors["fold_shared_id"] = shared_ids
        train_hashes = {self.cache.sha(r["audio"]): r["id"] for r in train}
        shared = [f'{r["id"]} shares audio with {train_hashes[h]}' for r in dev
                  if (h := self.cache.sha(r["audio"])) in train_hashes]
        if shared:
            errors["fold_shared_audio"] = shared
        self.cache.save()
        return errors

    def assert_clean(self, rows, *, allow_holdout: bool = False, dev_fold: int | None = None) -> None:
        rows = list(rows)
        errors = self.check(rows, allow_holdout=allow_holdout)
        if dev_fold is not None:
            errors.update(self.check_folds(rows, dev_fold))
        if errors:
            lines = ["SPLIT GUARD FAILED: the training data overlaps a frozen split."]
            for kind, items in errors.items():
                lines.append(f"  {kind}: {len(items)} (e.g. {'; '.join(items[:5])})")
            raise SystemExit("\n".join(lines))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--allow-holdout", action="store_true", help="Phase 7 only: the holdout may be trained on")
    parser.add_argument("--dev-fold", type=int, default=None, help="also check fold separation (rows need a 'fold' field)")
    args = parser.parse_args(argv)
    rows = [r for m in args.manifest for r in read_jsonl(m)]
    SplitGuard().assert_clean(rows, allow_holdout=args.allow_holdout, dev_fold=args.dev_fold)
    print(f"Split guard OK: {len(rows)} clips, {len({r['id'] for r in rows})} samples, no overlap with validation, "
          f"reserved{'' if args.allow_holdout else ', holdout'}; all audio under data/train")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
