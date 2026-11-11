"""Cross-fit fold assignment and the fixed trainer's resume helper."""
import tempfile
import unittest
from pathlib import Path

from training_code.asr_round2.crossfit_folds import assign_folds


class FoldTests(unittest.TestCase):
    def setUp(self):
        self.groups = [[f"s{i:03d}"] for i in range(90)] + [["s100", "s101", "s102"], ["s200", "s201"]]
        self.clips = {sid: 3 + (hash(sid) % 3 if False else int(sid[1:]) % 3) for g in self.groups for sid in g}

    def test_every_sample_gets_exactly_one_fold(self):
        fold_of = assign_folds(self.groups, self.clips)
        self.assertEqual(set(fold_of), {sid for g in self.groups for sid in g})
        self.assertEqual(set(fold_of.values()), {0, 1, 2})

    def test_audio_connected_samples_stay_together(self):
        fold_of = assign_folds(self.groups, self.clips)
        for group in self.groups:
            self.assertEqual(len({fold_of[sid] for sid in group}), 1, group)

    def test_assignment_is_deterministic_and_independent_of_input_order(self):
        a = assign_folds(self.groups, self.clips)
        b = assign_folds(list(reversed(self.groups)), self.clips)
        self.assertEqual(a, b)

    def test_folds_are_balanced_by_clip_count(self):
        fold_of = assign_folds(self.groups, self.clips)
        load = [sum(self.clips[s] for s, f in fold_of.items() if f == k) for k in range(3)]
        self.assertLessEqual(max(load) - min(load), 8)

    def test_two_folds_also_work(self):
        fold_of = assign_folds(self.groups, self.clips, folds=2)
        self.assertEqual(set(fold_of.values()), {0, 1})


class ResumeHelperTests(unittest.TestCase):
    def test_last_checkpoint_picks_the_highest_step_numerically(self):
        from training_code.asr_round2.common import last_checkpoint
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertIsNone(last_checkpoint(root / "none"))
            for step in (243, 486, 1000, 99):
                (root / f"checkpoint-{step}").mkdir()
            self.assertTrue(last_checkpoint(root).endswith("checkpoint-1000"))


if __name__ == "__main__":
    unittest.main()
