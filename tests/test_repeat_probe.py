import unittest

from codes.evaluation.repeat_probe import repeatability


class RepeatProbeTests(unittest.TestCase):
    def test_distinguishes_within_boot_and_across_boot_variation(self):
        rows = [{"id": "a", "boot": boot, "messages_sha256": "same", "output": text}
                for boot, text in ((0, "x"), (0, "x"), (1, "y"), (1, "y"))]
        result = repeatability(rows)["a"]
        self.assertEqual(result["n_runs"], 4)
        self.assertEqual(result["unique_outputs"], 2)
        self.assertEqual(result["within_boot_unique_outputs"], {"0": 1, "1": 1})

    def test_changed_inputs_cannot_be_called_nondeterminism(self):
        with self.assertRaises(ValueError):
            repeatability([{"id": "a", "boot": 0, "messages_sha256": "x", "output": "same"},
                           {"id": "a", "boot": 1, "messages_sha256": "y", "output": "same"}])


if __name__ == "__main__":
    unittest.main()
