import unittest

from codes.evaluation.error_analysis import analyse_sample, argument_diff, compare


TOOLS = {
    "reminders.create": {"kind": "write", "parameters": {"properties": {
        "content": {"type": "string", "x-match": "fuzzy"}, "time": {"type": "string"},
        "repeat": {"type": "string"}}}},
    "contacts.search": {"kind": "read", "parameters": {"properties": {"query": {"type": "string"}}}},
    "sms.send": {"kind": "write", "parameters": {"properties": {
        "contact_id": {"type": "string"}, "content": {"type": "string", "x-match": "fuzzy"}}}},
    "sys.ask_missing_info": {"kind": "meta", "parameters": {"properties": {
        "tool_name": {"type": "string"}, "params": {"type": "array", "items": {"type": "string"}}}}},
}


def score(n_pred, n_gold, pairs, sample_score, state=False):
    return {"id": "s", "sample_score": sample_score, "state_match": state, "matched_pairs": pairs,
            "unmatched_prediction_indices": [i for i in range(n_pred) if all(i != p for p, _ in pairs)],
            "unmatched_gold_indices": [i for i in range(n_gold) if all(i != g for _, g in pairs)]}


class ArgumentDiffTest(unittest.TestCase):
    def test_extra_optional_key_and_datetime(self):
        predicted = {"name": "reminders.create", "arguments": {
            "content": "đổ xăng", "time": "2026-11-21T09:00:00+07:00", "repeat": "once"}}
        gold = {"name": "reminders.create", "arguments": {"content": "Đổ xăng", "time": "2026-11-21T08:00:00+07:00"}}
        self.assertEqual(argument_diff(predicted, gold, TOOLS["reminders.create"]),
                         [("repeat", "extra_key"), ("time", "datetime")])


class AnalyseSampleTest(unittest.TestCase):
    def test_missed_clarification_is_primary(self):
        predicted = [{"name": "contacts.search", "arguments": {"query": "Lan"}},
                     {"name": "sms.send", "arguments": {"contact_id": "c_08", "content": "nhớ mang sạc"}}]
        gold = [{"name": "contacts.search", "arguments": {"query": "Lan"}},
                {"name": "sys.ask_missing_info", "arguments": {"tool_name": "sms.send", "params": ["contact_id"]}}]
        row = analyse_sample(score(2, 2, [[0, 0]], 0.0), predicted, gold, TOOLS, "finish")
        self.assertEqual(row["primary"], "missed_clarification")
        self.assertIn("extra_write", row["flags"])
        self.assertEqual(row["missing_tools"], ["sys.ask_missing_info"])

    def test_out_of_scope_and_success(self):
        acted = analyse_sample(score(1, 0, [], 0.0), [{"name": "contacts.search", "arguments": {"query": "x"}}],
                               [], TOOLS, "finish")
        self.assertEqual(acted["primary"], "acted_on_out_of_scope")
        ok = analyse_sample(score(0, 0, [], 1.0, state=True), [], [], TOOLS, "finish")
        self.assertEqual(ok["primary"], "success")

    def test_deadline_ranks_before_missing_call(self):
        gold = [{"name": "contacts.search", "arguments": {"query": "Lan"}},
                {"name": "sms.send", "arguments": {"contact_id": "c_1", "content": "a"}}]
        row = analyse_sample(score(1, 2, [[0, 0]], 0.0), gold[:1], gold, TOOLS, "deadline")
        self.assertEqual(row["primary"], "deadline_truncated")


class CompareTest(unittest.TestCase):
    def test_buckets(self):
        base = [{"id": "a", "sample_score": 1.0}, {"id": "b", "sample_score": 0.5}]
        other = [{"id": "a", "sample_score": 0.0}, {"id": "b", "sample_score": 0.5}]
        self.assertEqual(compare(base, other), {"buckets": {"base_only_full": 1, "neither_full": 1},
                                                "mean_points_difference": 50.0})


if __name__ == "__main__":
    unittest.main()
