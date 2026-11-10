"""Split guard: training data must not overlap validation, reserved, holdout, or leave data/train."""
import json
import tempfile
import unittest
from pathlib import Path

from training_code.asr_round2.split_guard import SplitGuard


def clip_rows(sid, kinds):
    return [{"id": sid, "kind": k, "turn_index": None if k == "request" else 0, "audio": "", "text": "x"} for k in kinds]


class SplitGuardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.base = self.data / "train"
        self.splits = self.root / "splits"
        self.splits.mkdir()
        records = []
        for sid, history in (("a", False), ("b", False), ("h", False), ("v", True), ("d", False), ("p", False)):
            (self.base / "audio" / sid).mkdir(parents=True)
            (self.base / "audio" / sid / f"{sid}.wav").write_bytes(f"audio-{sid}".encode())
            record = {"id": sid, "audio": f"audio/{sid}/{sid}.wav", "audio_text": sid, "history": [],
                      "label": {"tool_calls": []}}
            if history:
                (self.base / "audio" / sid / f"{sid}_u1.wav").write_bytes(f"audio-{sid}-u1".encode())
                record["history"] = [{"role": "user", "audio": f"audio/{sid}/{sid}_u1.wav", "audio_text": "u"}]
            records.append(record)
        (self.base / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
        for name, ids in (("train_ids.json", ["a", "b", "h"]), ("val_ids.json", ["v"]), ("development_ids.json", ["d"])):
            (self.splits / name).write_text(json.dumps({"ids": ids}), encoding="utf-8")
        self.holdout = self.root / "holdout.jsonl"
        self.holdout.write_text(json.dumps(self.row("h")) + "\n", encoding="utf-8")
        self.guard = SplitGuard(self.data, self.splits, self.holdout, cache_path=None)

    def row(self, sid, kind="request", turn=None, audio=None):
        name = f"{sid}.wav" if kind == "request" else f"{sid}_u1.wav"
        return {"id": sid, "kind": kind, "turn_index": turn, "text": "x",
                "audio": str(audio or self.base / "audio" / sid / name)}

    def test_clean_manifest_passes(self):
        self.assertEqual(self.guard.check([self.row("a"), self.row("b")]), {})
        self.guard.assert_clean([self.row("a"), self.row("b")])

    def test_validation_sample_is_rejected_by_id_and_hash(self):
        errors = self.guard.check([self.row("v")])
        self.assertIn("validation_id", errors)
        self.assertIn("not_in_pool", errors)
        self.assertIn("forbidden_audio_hash", errors)

    def test_reserved_sample_is_rejected(self):
        self.assertIn("reserved_id", self.guard.check([self.row("d")]))

    def test_renamed_copy_of_validation_audio_is_caught_by_hash(self):
        copy = self.base / "audio" / "a" / "innocent_name.wav"
        copy.write_bytes((self.base / "audio" / "v" / "v.wav").read_bytes())
        errors = self.guard.check([self.row("a", audio=copy)])
        self.assertEqual(list(errors), ["forbidden_audio_hash"])

    def test_validation_history_audio_is_covered_too(self):
        copy = self.base / "audio" / "b" / "b_u1.wav"
        copy.write_bytes((self.base / "audio" / "v" / "v_u1.wav").read_bytes())
        errors = self.guard.check([self.row("b", "history", 0, audio=copy)])
        self.assertIn("forbidden_audio_hash", errors)

    def test_holdout_blocked_unless_allowed(self):
        self.assertIn("holdout_id", self.guard.check([self.row("h")]))
        self.assertEqual(self.guard.check([self.row("h")], allow_holdout=True), {})

    def test_allow_holdout_does_not_unlock_validation(self):
        self.assertIn("validation_id", self.guard.check([self.row("h"), self.row("v")], allow_holdout=True))

    def test_audio_outside_data_train_is_rejected(self):
        outside = self.root / "elsewhere.wav"
        outside.write_bytes(b"some other audio")
        self.assertIn("outside_data_train", self.guard.check([self.row("a", audio=outside)]))

    def test_public_test_style_path_is_rejected(self):
        public = self.data / "public_test" / "audio" / "x.wav"
        public.parent.mkdir(parents=True)
        public.write_bytes(b"public audio")
        self.assertIn("outside_data_train", self.guard.check([self.row("a", audio=public)]))

    def test_missing_audio_and_duplicate_rows(self):
        missing = self.row("a", audio=self.base / "audio" / "a" / "nope.wav")
        self.assertIn("missing_audio", self.guard.check([missing]))
        self.assertIn("duplicate_rows", self.guard.check([self.row("a"), self.row("a")]))

    def test_assert_clean_exits_with_a_readable_message(self):
        with self.assertRaises(SystemExit) as caught:
            self.guard.assert_clean([self.row("v")])
        self.assertIn("SPLIT GUARD FAILED", str(caught.exception))
        self.assertIn("validation_id", str(caught.exception))

    def test_dev_fold_must_not_share_samples_or_audio(self):
        a, b = self.row("a"), self.row("b")
        self.assertEqual(self.guard.check_folds([{**a, "fold": 0}, {**b, "fold": 1}], 0), {})
        shared_id = self.guard.check_folds([{**a, "fold": 0}, {**self.row("a", "history", 0, audio=a["audio"]), "fold": 1}], 0)
        self.assertIn("fold_shared_id", shared_id)
        copy = self.base / "audio" / "b" / "copy.wav"
        copy.write_bytes((self.base / "audio" / "a" / "a.wav").read_bytes())
        shared_audio = self.guard.check_folds([{**a, "fold": 0}, {**self.row("b", audio=copy), "fold": 1}], 0)
        self.assertIn("fold_shared_audio", shared_audio)


if __name__ == "__main__":
    unittest.main()
