import unittest

from codes.evaluation.deadline_comparison import timed_metrics


class DeadlineComparisonTests(unittest.TestCase):
    def test_timing_gate_distinct_from_quality_and_joins_ids(self):
        scores = [{"id": "a", "sample_score": 1, "strict_calls_and_state": True},
                  {"id": "b", "sample_score": .5, "strict_calls_and_state": False}]
        row = {"tool_calls": [], "state_hash": "f" * 64}
        rows = [{**row, "id": "b", "time": 20000}, {**row, "id": "a", "time": 30001}]
        result = timed_metrics(scores, rows)
        self.assertEqual(result["local_score_100"], 75)
        self.assertEqual(result["observed_timing_gated_score_100"], 25)
        self.assertEqual(result["strict_success_count"], 1)
        self.assertEqual(result["strict_success_within_30s"], 0)
        self.assertEqual(result["within_30s"], 1)

    def test_missing_and_duplicate_timing_ids_rejected(self):
        scores = [{"id": "a", "sample_score": 1, "strict_calls_and_state": True}]
        for rows in ([], [{"id": "b", "time": 1000}], [{"id": "a", "time": True}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                timed_metrics(scores, rows)


if __name__ == "__main__":
    unittest.main()
