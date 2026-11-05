"""Strict benchmark diagnostics are deliberately separate from fuzzy scoring."""
import unittest

from codes.agent.benchmark import select_suite, strict_metrics, summarize


class BenchmarkTests(unittest.TestCase):
    def test_strict_matching_ignores_order_but_counts_duplicates(self):
        a = {"name": "wallet.pay", "arguments": {"amount": 10}}
        b = {"name": "wallet.balance", "arguments": {}}
        pred = {"tool_calls": [b, a], "state_hash": "same"}
        self.assertTrue(strict_metrics(pred, [a, b], "same")["strict_calls_and_state"])
        pred["tool_calls"] = [a, a]
        metrics = strict_metrics(pred, [a, b], "same")
        self.assertFalse(metrics["exact_calls"])
        self.assertEqual(metrics["strict_call_f1"], .5)

    def test_state_and_argument_types_matter(self):
        gold = [{"name": "test.set", "arguments": {"amount": 1}}]
        pred = {"tool_calls": [{"name": "test.set", "arguments": {"amount": True}}], "state_hash": "x"}
        self.assertFalse(strict_metrics(pred, gold, "x")["exact_calls"])
        pred["tool_calls"] = gold
        self.assertFalse(strict_metrics(pred, gold, "y")["strict_calls_and_state"])
        self.assertFalse(strict_metrics(None, [], "y")["strict_calls_and_state"])

    def test_empty_gold_and_failed_or_slow_runs_are_reported_separately(self):
        metrics = strict_metrics({"tool_calls": [], "state_hash": "x"}, [], "x")
        self.assertEqual(metrics["strict_call_f1"], 1)
        rows = [{**metrics, "status": "failed", "termination_reason": "deadline", "elapsed_seconds": 29},
                {**metrics, "status": "completed", "termination_reason": "finish", "elapsed_seconds": 2}]
        result = summarize(rows)
        self.assertEqual(result["strict_calls_and_state"], 1)
        self.assertEqual(result["strict_success_completed_within_28s"], 1)
        self.assertEqual(result["terminations"], {"deadline": 1, "finish": 1})

    def test_suite_is_reproducible_and_has_unique_ids(self):
        records = [{"id": str(i), "history": [{}] * (i % 8), "label": {"tool_calls": [
            {"name": "sys.ask_missing_info" if i % 4 == 0 else "test.read"} for _ in range(i % 3)]}}
            for i in range(60)]
        a = select_suite(records, size=30)
        self.assertEqual(a, select_suite(records, size=30))
        self.assertEqual(len(a["ids"]), 30)
        self.assertEqual(len(set(a["ids"])), 30)
        self.assertTrue(all(a["selection_groups"].values()))


if __name__ == "__main__":
    unittest.main()
