"""Frozen selection, grouping, development exclusion and immutable split files."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from codes.evaluation.splits import build_partitions, save_partitions


CATALOG = {"apps": [{"id": "a", "group": "home", "tools": [
    {"name": "a.read", "kind": "read"}, {"name": "a.write", "kind": "write"}]},
    {"id": "sys", "group": "system", "tools": [{"name": "sys.ask_missing_info", "kind": "meta"}]}]}


def fixture(n=40):
    records, jobs = [], []
    for i in range(n):
        sid = f"train_{i:04d}"
        calls = ([] if i % 4 == 0 else [{"name": "sys.ask_missing_info", "arguments": {"tool_name": "a.write"}}]
                 if i % 4 == 1 else [{"name": "a.read", "arguments": {}}] if i % 4 == 2 else [
                     {"name": "a.read", "arguments": {}}, {"name": "a.write", "arguments": {}}])
        record = {"id": sid, "audio": f"audio/{sid}.wav", "history": [], "label": {"tool_calls": calls}}
        clips = [{"kind": "request", "turn_index": None, "audio": record["audio"],
                  "audio_sha256": hashlib.sha256(sid.encode()).hexdigest()}]
        records.append(record); jobs.append({"id": sid, "clips": clips})
    return records, jobs


class SplitTests(unittest.TestCase):
    def test_reproducible_strata_and_disjoint_full_coverage(self):
        records, jobs = fixture()
        kwargs = {"excluded_ids": {"train_0000", "train_0001"}, "size": 8, "seed": 0}
        parts, stats = build_partitions(records, CATALOG, jobs, **kwargs)
        self.assertEqual((parts, stats), build_partitions(records, CATALOG, jobs, **kwargs))
        self.assertEqual(stats["counts"], {"development": 2, "validation": 8, "train": 30})
        self.assertEqual(stats["validation_target_strata"], stats["partition_strata"]["validation"])
        self.assertEqual(len(set(sum(parts.values(), []))), 40)
        other, _ = build_partitions(records, CATALOG, jobs, **{**kwargs, "seed": 1})
        self.assertNotEqual(parts["validation"], other["validation"])

    def test_duplicates_expand_reserved_and_stay_in_one_partition(self):
        records, jobs = fixture(8)
        jobs[1]["clips"][0]["audio_sha256"] = jobs[0]["clips"][0]["audio_sha256"]
        jobs[3]["clips"][0]["audio_sha256"] = jobs[2]["clips"][0]["audio_sha256"]
        parts, stats = build_partitions(records, CATALOG, jobs, excluded_ids={"train_0000"}, size=2)
        self.assertEqual(parts["development"], ["train_0000", "train_0001"])
        self.assertEqual(stats["shared_hashes_across_samples"], 2)
        for members in parts.values():
            self.assertEqual("train_0002" in members, "train_0003" in members)

    def test_indivisible_groups_can_make_requested_size_impossible(self):
        records, jobs = fixture(4)
        jobs[1]["clips"][0]["audio_sha256"] = jobs[0]["clips"][0]["audio_sha256"]
        jobs[3]["clips"][0]["audio_sha256"] = jobs[2]["clips"][0]["audio_sha256"]
        with self.assertRaisesRegex(ValueError, "without splitting"):
            build_partitions(records, CATALOG, jobs, excluded_ids=set(), size=1)

    def test_unknown_exclusion_split_and_audio_identity_rejected(self):
        records, jobs = fixture()
        for kwargs in ({"excluded_ids": {"missing"}}, {"excluded_ids": set(), "split": "public_test"}):
            with self.assertRaises(ValueError): build_partitions(records, CATALOG, jobs, size=8, **kwargs)
        jobs[0]["clips"][0]["turn_index"] = 1
        with self.assertRaises(ValueError): build_partitions(records, CATALOG, jobs, excluded_ids=set(), size=8)

    def test_freeze_writes_provenance_and_refuses_overwrite(self):
        records, jobs = fixture()
        parts, stats = build_partitions(records, CATALOG, jobs, excluded_ids=set(), size=8)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "splits"
            meta = save_partitions(output, parts, stats, {"dataset_sha256": "dataset", "seed": 0})
            val = json.loads((output / "val_ids.json").read_text())
            self.assertEqual(val["ids"], parts["validation"])
            self.assertEqual(val["source_split"], "train")
            for filename, digest in meta["file_sha256"].items():
                self.assertEqual(hashlib.sha256((output / filename).read_bytes()).hexdigest(), digest)
            before = (output / "val_ids.json").read_bytes()
            with self.assertRaises(ValueError): save_partitions(output, parts, stats, {})
            self.assertEqual((output / "val_ids.json").read_bytes(), before)


if __name__ == "__main__": unittest.main()
