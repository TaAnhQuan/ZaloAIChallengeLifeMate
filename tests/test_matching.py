"""Local matcher: published core rules and explicitly conservative edge cases."""
import unicodedata
import unittest

from codes.evaluation.matching import (calls_equal, fuzzy_equal, maximum_matching,
                                     score_sample, token_f1, value_equal)


TOOLS = {"sms.send": {"parameters": {"properties": {
    "contact_id": {"type": "string"}, "content": {"type": "string", "x-match": "fuzzy"}}}},
    "sys.ask_missing_info": {"parameters": {}}, "wallet.pay": {"parameters": {}}}


def call(content="a b c d e", contact="c_01"):
    return {"name": "sms.send", "arguments": {"contact_id": contact, "content": content}}


def row(calls, state="right"):
    return {"id": "train_fixture", "tool_calls": calls, "state_hash": state}


class MatchingTests(unittest.TestCase):
    def test_fuzzy_threshold_is_strict(self):
        self.assertEqual(token_f1("a b c d e", "a b c x y"), 0.6)
        self.assertFalse(fuzzy_equal("a b c d e", "a b c x y"))
        self.assertTrue(fuzzy_equal("a b c d e", "a b c d x"))

    def test_unicode_lowercase_without_wer_normalization(self):
        self.assertTrue(fuzzy_equal("NHỚ MANG TÀI LIỆU", unicodedata.normalize("NFD", "nhớ mang tài liệu")))
        self.assertFalse(fuzzy_equal("hello,", "hello"))
        self.assertFalse(fuzzy_equal("500", "năm trăm"))

    def test_token_multiplicity_and_empty_strings(self):
        self.assertEqual(token_f1("a a a a", "a"), .4)
        self.assertFalse(fuzzy_equal("a a a a", "a"))
        self.assertTrue(fuzzy_equal("", " \t"))
        self.assertFalse(fuzzy_equal("", "word"))

    def test_maximum_matching_escapes_greedy_trap(self):
        self.assertEqual(maximum_matching([[0, 1], [0]], 2), [(0, 1), (1, 0)])
        self.assertEqual(maximum_matching([[], []], 0), [])
        with self.assertRaises(ValueError): maximum_matching([[2]], 2)

    def test_real_fuzzy_graph_needs_rematching(self):
        # First prediction matches both golds; second matches only the first.
        gold = [call("a b c"), call("a b d")]
        predictions = [call("a b"), call("a c")]
        result = score_sample(row(predictions), gold, "right", TOOLS)
        self.assertEqual(result["n_matched"], 2)
        self.assertEqual(result["sample_score"], 1)

    def test_call_order_ignored_and_duplicates_count_once_each(self):
        a, b = call(), call(contact="c_02")
        self.assertEqual(score_sample(row([b, a]), [a, b], "right", TOOLS)["sample_score"], 1)
        result = score_sample(row([a, a]), [a], "right", TOOLS)
        self.assertEqual(result["n_matched"], 1)
        self.assertAlmostEqual(result["call_f1"], 2 / 3)
        self.assertEqual(len(result["unmatched_prediction_indices"]), 1)

    def test_hash_gate_including_empty_gold(self):
        result = score_sample(row([call()], "wrong"), [call()], "right", TOOLS)
        self.assertEqual(result["call_f1"], 1)
        self.assertEqual(result["sample_score"], 0)
        self.assertEqual(score_sample(row([]), [], "right", TOOLS)["sample_score"], 1)
        self.assertEqual(score_sample(row([], "wrong"), [], "right", TOOLS)["sample_score"], 0)
        self.assertEqual(score_sample(row([call()]), [], "right", TOOLS)["sample_score"], 0)

    def test_non_fuzzy_ids_keys_and_tool_names_exact(self):
        self.assertFalse(calls_equal(call(contact="C_01"), call(), TOOLS))
        extra = call(); extra["arguments"]["note"] = None
        self.assertFalse(calls_equal(extra, call(), TOOLS))
        self.assertFalse(calls_equal({"name": "unknown.tool", "arguments": {}}, call(), TOOLS))

    def test_strict_types_order_and_nested_annotations(self):
        self.assertFalse(value_equal(True, 1))
        self.assertFalse(value_equal(1.0, 1))
        self.assertFalse(value_equal(["a", "b"], ["b", "a"]))
        schema = {"properties": {"items": {"items": {"properties": {"text": {"x-match": "fuzzy"}}}}}}
        a = {"items": [{"text": "NHỚ MANG", "id": "x"}]}
        b = {"items": [{"text": "nhớ mang", "id": "x"}]}
        self.assertTrue(value_equal(a, b, schema))
        self.assertFalse(value_equal(a, b, schema, fuzzy=False))
        b["items"][0]["id"] = "y"
        self.assertFalse(value_equal(a, b, schema))

    def test_clarification_and_rejected_calls_still_count(self):
        ask = {"name": "sys.ask_missing_info", "arguments": {"tool_name": "phone.call", "params": ["contact_id"]}}
        bad = {"name": "wallet.pay", "arguments": {"not_an_argument": 1}}
        result = score_sample(row([bad, ask]), [ask], "right", TOOLS)
        self.assertAlmostEqual(result["sample_score"], 2 / 3)
        self.assertEqual(result["n_predicted"], 2)


if __name__ == "__main__": unittest.main()
