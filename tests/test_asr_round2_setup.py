"""Round-2 setup tools: validation-look counter and paired bootstrap."""
import json
import tempfile
import unittest
from pathlib import Path

from training_code.asr_round2 import paired_bootstrap as pb
from training_code.asr_round2 import validation_looks as vl


class ValidationLooksTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "looks.json"
        self.splits = self.root / "splits"
        self.splits.mkdir()
        (self.splits / "val_ids.json").write_text(json.dumps({"ids": ["v1", "v2"]}), encoding="utf-8")

    def test_fresh_counter_is_zero_and_keeps_the_prior_looks_separate(self):
        self.assertEqual(vl.status(self.path)["used"], 0)
        consumed = vl.consume("A parity", "out1", self.path)
        self.assertEqual(consumed, 1)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertTrue(data["prior_looks_not_counted"])
        self.assertEqual(data["looks"][0]["purpose"], "A parity")

    def test_same_key_is_one_look_so_resuming_is_free(self):
        vl.consume("A", "out1", self.path)
        self.assertEqual(vl.consume("A again", "out1", self.path), 1)

    def test_a_fourth_look_is_refused_with_the_history(self):
        for i in range(3):
            vl.consume(f"look {i}", f"out{i}", self.path)
        with self.assertRaises(vl.ValidationLooksExhausted) as caught:
            vl.consume("one too many", "out3", self.path)
        self.assertIn("look 0", str(caught.exception))
        self.assertEqual(vl.status(self.path)["used"], 3)
        self.assertEqual(vl.consume("repeat of look 1", "out1", self.path), 3)       # known key still passes

    def test_guard_counts_only_validation_samples(self):
        self.assertIsNone(vl.guard_decode(["t1", "t2"], "holdout", "k1", self.path, self.splits))
        self.assertEqual(vl.status(self.path)["used"], 0)
        self.assertEqual(vl.guard_decode(["t1", "v2"], "val", "k2", self.path, self.splits), 1)

    def test_refusal_is_a_system_exit(self):
        self.assertTrue(issubclass(vl.ValidationLooksExhausted, SystemExit))


class PairedBootstrapTests(unittest.TestCase):
    def scores(self, shift=0.0, n=60):
        base = {f"c{i}": (i % 5) / 4 for i in range(n)}
        return base, {k: min(1.0, v + shift) for k, v in base.items()}

    def test_identical_runs_have_zero_difference(self):
        base, new = self.scores(0.0)
        r = pb.paired_bootstrap(new, base)
        self.assertEqual((r["mean_diff"], r["better"], r["worse"], r["tied"]), (0.0, 0, 0, 60))
        self.assertLessEqual(r["ci95"][0], 0.0)
        self.assertGreaterEqual(r["ci95"][1], 0.0)

    def test_a_consistent_gain_has_an_interval_above_zero(self):
        base = {f"c{i}": 0.0 for i in range(80)}
        new = {k: 0.1 for k in base}
        r = pb.paired_bootstrap(new, base)
        self.assertAlmostEqual(r["mean_diff"], 10.0)
        self.assertGreater(r["ci95"][0], 0.0)

    def test_mixed_wins_and_losses_cross_zero(self):
        base = {f"c{i}": 0.5 for i in range(100)}
        new = {k: (1.0 if int(k[1:]) % 2 else 0.0) for k in base}
        r = pb.paired_bootstrap(new, base)
        self.assertEqual((r["better"], r["worse"]), (50, 50))
        self.assertLess(r["ci95"][0], 0.0)
        self.assertGreater(r["ci95"][1], 0.0)

    def test_deterministic_for_a_seed_and_different_for_another(self):
        base = {f"c{i}": 0.3 for i in range(90)}
        new = {k: 0.3 + ((int(k[1:]) * 37) % 11 - 4) / 40 for k in base}           # irregular gains and losses
        a, b = pb.paired_bootstrap(new, base, seed=0), pb.paired_bootstrap(new, base, seed=0)
        self.assertEqual(a, b)
        self.assertNotEqual(a["ci95"], pb.paired_bootstrap(new, base, seed=1)["ci95"])

    def test_runs_must_cover_the_same_cases(self):
        with self.assertRaises(ValueError):
            pb.paired_bootstrap({"a": 1.0}, {"b": 1.0})

    def test_loads_a_report_folder_or_a_samples_file(self):
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "report"
            (report / "score").mkdir(parents=True)
            rows = [{"id": "x", "sample_score": 0.25}, {"id": "y", "sample_score": 1.0}]
            samples = report / "score" / "samples.jsonl"
            samples.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            self.assertEqual(pb.load_scores(report), {"x": 0.25, "y": 1.0})
            self.assertEqual(pb.load_scores(samples), {"x": 0.25, "y": 1.0})
            with self.assertRaises(FileNotFoundError):
                pb.load_scores(Path(d))

    def test_format_mentions_the_interval(self):
        base, new = self.scores(0.1)
        text = pb.format_result(pb.paired_bootstrap(new, base))
        self.assertIn("95% interval", text)


if __name__ == "__main__":
    unittest.main()
