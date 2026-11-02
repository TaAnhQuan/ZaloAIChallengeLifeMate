"""Meaningful failure cases for gold replay; no competition data required."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from codes.evaluation.replay import load_records, load_runtime, replay_sample, summarize


def hash_state(state):
    # Mimic the important scorer behavior: a free-text change can be hash-neutral.
    state = copy.deepcopy(state)
    for app in state.values():
        app.pop("content", None)
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


class Session:
    def __init__(self, initial, final, results, log=None):
        self.initial, self.final = initial, final
        self.results, self.forced_log = results, log
        self.calls = []

    def get_state(self):
        return copy.deepcopy(self.final if self.calls else self.initial)

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments)})
        return self.results[len(self.calls) - 1]

    def get_tool_calls(self):
        return self.calls if self.forced_log is None else self.forced_log

    def get_state_hash(self):
        return hash_state(self.get_state())


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.initial = {"wallet": {"balance": 100}, "alarm": {"hour": 6}}
        self.final = {"wallet": {"balance": 50}, "alarm": {"hour": 6}}
        self.record = {
            "id": "train_example",
            "label": {
                "tool_calls": [{"name": "wallet.pay", "arguments": {"amount": 50}}],
                "tool_results": [{"ok": True}],
                "final_state": {"wallet": {"balance": 50}},
            },
        }

    def run_sample(self, session):
        with patch("builtins.open", side_effect=AssertionError("must not open state files")):
            factory_calls = []

            def factory(*args, **kwargs):
                factory_calls.append((args, kwargs))
                return session

            row = replay_sample(self.record, data_root=Path("data"),
                                tool_env=factory, hash_state=hash_state)
        self.assertEqual(factory_calls, [(("train", "train_example"), {"root": Path("data")})])
        return row

    def test_success_uses_one_session_and_preserves_unchanged_apps(self):
        row = self.run_sample(Session(self.initial, self.final, [{"ok": True}]))
        self.assertTrue(row["passed"])
        self.assertTrue(row["exact_state_match"])

    def test_unintended_change_to_unlabeled_app_fails_hash(self):
        final = copy.deepcopy(self.final)
        final["alarm"]["hour"] = 9
        row = self.run_sample(Session(self.initial, final, [{"ok": True}]))
        self.assertFalse(row["passed"])
        self.assertFalse(row["checks"]["state_hash_match"])
        self.assertEqual(row["state_mismatch_apps"], ["alarm"])

    def test_hash_neutral_text_difference_is_reported_separately(self):
        final = copy.deepcopy(self.final)
        final["wallet"]["content"] = "different free text"
        row = self.run_sample(Session(self.initial, final, [{"ok": True}]))
        self.assertTrue(row["passed"])
        self.assertFalse(row["exact_state_match"])

    def test_empty_gold_is_checked_without_any_tool_calls(self):
        self.record["label"] = {"tool_calls": [], "tool_results": [], "final_state": {}}
        row = self.run_sample(Session(self.initial, self.initial, []))
        self.assertTrue(row["passed"])
        self.assertEqual(row["n_calls"], 0)

    def test_schema_rejection_remains_a_failure_even_if_gold_records_it(self):
        result = {"ok": False, "error": "invalid arguments"}
        self.record["label"]["tool_results"] = [result]
        self.record["label"]["final_state"] = {}
        row = self.run_sample(Session(self.initial, self.initial, [result]))
        self.assertFalse(row["passed"])
        self.assertTrue(row["checks"]["tool_results_match"])
        self.assertEqual(row["rejected_call_indices"], [0])

    def test_business_noop_is_not_a_schema_rejection(self):
        result = {"ok": True, "done": False, "message": "insufficient funds"}
        self.record["label"]["tool_results"] = [result]
        self.record["label"]["final_state"] = {}
        row = self.run_sample(Session(self.initial, self.initial, [result]))
        self.assertTrue(row["passed"])

    def test_result_mismatch_fails_even_when_final_state_matches(self):
        row = self.run_sample(Session(self.initial, self.final, [{"ok": True, "extra": 1}]))
        self.assertFalse(row["passed"])
        self.assertTrue(row["checks"]["state_hash_match"])
        self.assertEqual(row["result_mismatch_indices"], [0])

    def test_missing_call_log_is_detected(self):
        row = self.run_sample(Session(self.initial, self.final, [{"ok": True}], log=[]))
        self.assertFalse(row["checks"]["call_log_match"])

    def test_exception_is_recorded_and_summary_keeps_failure(self):
        with patch.object(Session, "call", side_effect=RuntimeError("broken tool")):
            row = self.run_sample(Session(self.initial, self.final, []))
        self.assertEqual(row["error"]["type"], "RuntimeError")
        summary = summarize([row])
        self.assertEqual(summary["n_errors"], 1)
        self.assertEqual(summary["n_failed"], 1)
        self.assertEqual(summary["failed_ids"], ["train_example"])

    def test_duplicate_ids_are_rejected_before_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text((json.dumps(self.record) + "\n") * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate sample id"):
                load_records(path)

    def test_wrong_split_import_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "train" / "zaic_tools"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package.parent / "train_tools_catalog.json").write_text("{}", encoding="utf-8")
            wrong = types.ModuleType("zaic_tools")
            wrong.__file__ = str(root / "public_test" / "zaic_tools" / "__init__.py")
            with patch.dict("sys.modules", {"zaic_tools": wrong}):
                with self.assertRaisesRegex(RuntimeError, "fresh Python process"):
                    load_runtime(root)


if __name__ == "__main__":
    unittest.main()
