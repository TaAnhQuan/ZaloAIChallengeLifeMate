"""recognition_to_hyp, determinism_check and the Phase C decision rule."""
import json
import tempfile
import unittest
from pathlib import Path

from training_code.asr_round2.determinism_check import compare, main as determinism_main
from training_code.asr_round2.phase_c_report import decide
from training_code.asr_round2.recognition_to_hyp import convert

RECORDS = {"a": {"audio_text": "gọi anh Long", "history": [{"role": "user", "audio_text": "xin chào"},
                                                             {"role": "assistant", "text": "x"}]}}


class ConvertTests(unittest.TestCase):
    def test_gold_text_is_attached_per_clip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "recognized.jsonl"
            row = {"id": "a", "asr_seconds": 1.5, "peak_allocated_gib": None, "clips": [
                {"kind": "request", "turn_index": None, "audio": "audio/a.wav", "audio_sha256": "0" * 64, "text": "gọi anh Lâm"},
                {"kind": "history", "turn_index": 0, "audio": "audio/a_u1.wav", "audio_sha256": "1" * 64, "text": "xin chào"}]}
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            rows = convert(path, RECORDS)
        self.assertEqual([(r["kind"], r["ref"], r["hyp"]) for r in rows],
                         [("request", "gọi anh Long", "gọi anh Lâm"), ("history", "xin chào", "xin chào")])
        self.assertEqual(rows[0]["sample_seconds"], 1.5)


class DeterminismTests(unittest.TestCase):
    def rows(self, texts, seconds=1.0):
        return [{"id": f"s{i}", "kind": "request", "turn_index": None, "hyp": t, "sample_seconds": seconds} for i, t in enumerate(texts)]

    def test_identical_runs(self):
        r = compare(self.rows(["a", "b"]), self.rows(["a", "b"]))
        self.assertEqual((r["identical"], r["different"]), (2, []))

    def test_difference_is_reported(self):
        r = compare(self.rows(["a", "b"]), self.rows(["a", "c"]))
        self.assertEqual(r["identical"], 1)
        self.assertEqual(r["different"], [("s1", "request", None)])

    def test_different_clips_are_refused(self):
        with self.assertRaises(ValueError):
            compare(self.rows(["a"]), self.rows(["a", "b"]))

    def test_exit_code_is_nonzero_on_a_difference(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            a.write_text("".join(json.dumps(r) + "\n" for r in self.rows(["x", "y"])), encoding="utf-8")
            b.write_text("".join(json.dumps(r) + "\n" for r in self.rows(["x", "z"])), encoding="utf-8")
            self.assertEqual(determinism_main(["--a", str(a), "--b", str(a), "--output", str(Path(d) / "ok.md")]), 0)
            self.assertEqual(determinism_main(["--a", str(a), "--b", str(b), "--output", str(Path(d) / "bad.md")]), 3)


class PhaseCRuleTests(unittest.TestCase):
    SETS = ("clean", "noise15", "noise10", "reverb", "speed090", "speed110", "codec", "mixed")

    def model(self, wer):
        return {s: {"norm_wer": wer if isinstance(wer, float) else wer[s]} for s in self.SETS}

    def test_clear_gain_with_clean_not_worse_is_adopted(self):
        base = self.model(0.20)
        other = self.model({**{s: 0.17 for s in self.SETS}, "clean": 0.20})
        v = decide(base, other)
        self.assertTrue(v["adopt"])
        self.assertAlmostEqual(v["gain_8sets"], 2.625, places=3)

    def test_gain_but_clean_much_worse_is_not_adopted(self):
        base = self.model(0.20)
        other = self.model({**{s: 0.15 for s in self.SETS}, "clean": 0.21})
        self.assertFalse(decide(base, other)["adopt"])

    def test_small_gain_is_not_adopted(self):
        self.assertFalse(decide(self.model(0.20), self.model(0.195))["adopt"])


if __name__ == "__main__":
    unittest.main()
