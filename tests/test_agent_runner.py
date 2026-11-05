"""Controller behavior with isolated scripted backends and in-memory tool state."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from codes.agent.inputs import AgentRequest
from codes.agent.runner import Limits, run_sample
from codes.agent.runtime import load_runtime
from codes.agent.submission import validate_rows, write_results


def call(name="wallet.pay", **arguments):
    return json.dumps({"action": "call", "name": name, "arguments": arguments})


FINISH = '{"action":"finish"}'


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Backend:
    is_production = False

    def __init__(self, outputs, hook=None):
        self.outputs = iter(outputs)
        self.messages = []
        self.hook = hook

    def generate(self, messages, *, max_new_tokens, deadline):
        self.messages.append(messages)
        if self.hook:
            self.hook(messages, max_new_tokens, deadline)
        result = next(self.outputs)
        if isinstance(result, Exception):
            raise result
        return result


class Env:
    def __init__(self, *, business_failure=False, rejected=False, explode=False, bad_snapshot=False):
        self.balance = 100
        self.calls = []
        self.validations = []
        self.business_failure = business_failure
        self.rejected = rejected
        self.explode = explode
        self.bad_snapshot = bad_snapshot

    def validate(self, name, arguments):
        self.validations.append((name, arguments))
        return {"ok": name != "wallet.pay" or type(arguments.get("amount")) is int}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments)})
        if self.rejected:
            return {"ok": False, "error": "schema rejection"}
        if name == "wallet.balance":
            return {"ok": True, "balance": self.balance}
        if name == "wallet.pay" and not self.business_failure:
            self.balance -= arguments["amount"]
        if self.explode:
            raise RuntimeError("uncertain outcome after write")
        return {"ok": True, "done": not self.business_failure}

    def get_tool_calls(self):
        return copy.deepcopy(self.calls)

    def get_state_hash(self):
        if self.bad_snapshot:
            raise RuntimeError("snapshot unavailable")
        return hashlib.sha256(str(self.balance).encode()).hexdigest()


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.request = AgentRequest("Gửi tiền", {}, (
            {"role": "assistant", "turn_index": 0, "tool_calls": [
                {"name": "wallet.pay", "arguments": {"amount": 99}}]},),
            tuple({"name": name} for name in ("wallet.pay", "wallet.balance", "sys.ask_missing_info")))
        self.clock = Clock()
        self.env = Env()
        self.factory_calls = 0

    def factory(self):
        self.factory_calls += 1
        return self.env

    def run_agent(self, outputs, **kwargs):
        self.backend = Backend(outputs)
        return run_sample("sample", self.request, env_factory=self.factory,
                          backend=self.backend, release=False, clock=self.clock, **kwargs)

    def test_no_call_does_not_replay_history(self):
        result = self.run_agent([FINISH])
        self.assertEqual(self.factory_calls, 1)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.submission["tool_calls"], [])
        self.assertEqual(result.submission["state_hash"], self.env.get_state_hash())
        self.assertNotIn("sample", self.backend.messages[0][1]["content"])

    def test_lookup_then_write_gets_actual_result_feedback(self):
        result = self.run_agent([call("wallet.balance"), call(amount=30), FINISH])
        self.assertEqual(self.env.balance, 70)
        self.assertEqual(result.submission["tool_calls"], self.env.get_tool_calls())
        self.assertEqual(result.submission["state_hash"], self.env.get_state_hash())
        feedback = json.loads(self.backend.messages[1][-1]["content"])
        self.assertEqual(feedback["result"]["balance"], 100)
        self.assertEqual(self.backend.messages[1][-1]["role"], "tool")
        self.assertEqual(self.backend.messages[1][-1]["name"], "wallet.balance")
        self.assertEqual(result.attempts, 3)

    def test_parse_schema_and_availability_repairs_execute_nothing_until_valid(self):
        result = self.run_agent(['bad JSON', call("unknown.write"), call(amount="30"),
                                 call(amount=30), FINISH])
        self.assertEqual(len(self.env.calls), 1)
        self.assertEqual(len(self.env.validations), 2)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.attempts, 5)

    def test_partial_work_then_ask_stops_immediately(self):
        result = self.run_agent([call(amount=10), call("sys.ask_missing_info", params=["name"]),
                                 call(amount=90)])
        self.assertEqual(result.termination_reason, "clarification")
        self.assertEqual(self.env.balance, 90)
        self.assertEqual(len(self.env.calls), 2)

    def test_business_failure_is_observed_without_automatic_retry(self):
        self.env.business_failure = True
        result = self.run_agent([call(amount=200), FINISH])
        self.assertEqual(self.env.balance, 100)
        self.assertEqual(len(self.env.calls), 1)
        feedback = json.loads(self.backend.messages[1][-1]["content"])
        self.assertEqual(feedback["result"], {"ok": True, "done": False})
        self.assertEqual(result.status, "completed")

    def test_executed_rejected_calls_stay_in_submission(self):
        self.env.rejected = True
        result = self.run_agent([call(amount=10), FINISH])
        self.assertEqual(len(result.submission["tool_calls"]), 1)
        self.assertEqual(result.trace[-1]["event"], "generation")
        self.assertTrue(any(t.get("result", {}).get("ok") is False for t in result.trace))

    def test_call_and_generation_limits(self):
        result = self.run_agent([call(amount=10)] * 3, limits=Limits(max_calls=2))
        self.assertEqual(result.termination_reason, "call_limit")
        self.assertEqual(len(self.env.calls), 2)
        result = self.run_agent(['invalid'] * 3, limits=Limits(max_attempts=2))
        self.assertEqual(result.termination_reason, "attempt_limit")
        self.assertEqual(result.attempts, 2)

    def test_late_generation_never_executes_action(self):
        def late(messages, tokens, deadline):
            self.assertEqual(tokens, 256)
            self.assertEqual(deadline, 28.0)
            self.clock.now = 29
        backend = Backend([call(amount=30)], hook=late)
        result = run_sample("sample", self.request, env_factory=self.factory,
                            backend=backend, release=False, clock=self.clock)
        self.assertEqual(result.termination_reason, "deadline")
        self.assertEqual(result.status, "failed")
        self.assertEqual(self.env.calls, [])

    def test_backend_error_after_write_preserves_state_and_log(self):
        result = self.run_agent([call(amount=10), RuntimeError("model failed")])
        self.assertEqual(self.env.balance, 90)
        self.assertEqual(result.termination_reason, "execution_error")
        self.assertEqual(result.submission["tool_calls"], self.env.calls)
        self.assertEqual(self.factory_calls, 1)

    def test_uncertain_write_is_not_retried(self):
        self.env.explode = True
        result = self.run_agent([call(amount=10), call(amount=10)])
        self.assertEqual(self.env.balance, 90)
        self.assertEqual(len(self.env.calls), 1)
        self.assertEqual(result.termination_reason, "execution_error")
        self.assertEqual(result.submission["state_hash"], self.env.get_state_hash())

    def test_missing_snapshot_blocks_export(self):
        self.env.bad_snapshot = True
        result = self.run_agent([FINISH])
        self.assertIsNone(result.submission)
        self.assertEqual(result.termination_reason, "snapshot_error")
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            write_results([result], output_dir=Path(tmp), expected_ids=["sample"])

    def test_release_rejects_script_before_opening_env(self):
        with self.assertRaisesRegex(ValueError, "production"):
            run_sample("sample", self.request, env_factory=self.factory, backend=Backend([FINISH]))
        self.assertEqual(self.factory_calls, 0)

    def test_preview_and_complete_output_are_separate(self):
        result = self.run_agent([call(amount=10), FINISH])
        with tempfile.TemporaryDirectory() as tmp:
            path = write_results([result], output_dir=Path(tmp), expected_ids=["sample"])
            self.assertEqual(path.name, "preview.jsonl")
            self.assertEqual(json.loads(path.read_text()), result.submission)
            self.assertFalse((Path(tmp) / "submission.jsonl").exists())
            with self.assertRaisesRegex(ValueError, "production"):
                write_results([result], output_dir=Path(tmp), expected_ids=["sample"], complete=True)

    def test_output_rejects_duplicate_missing_ids_and_fake_hash(self):
        row = self.run_agent([FINISH]).submission
        for rows, ids in (([row, row], ["sample"]), ([row], ["other"]),
                          ([row], ["sample", "sample"])):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate_rows(rows, ids)
        row["state_hash"] = "placeholder"
        with self.assertRaises(ValueError):
            validate_rows([row], ["sample"])

    def test_invalid_limits_rejected(self):
        for values in ({"seconds": float("nan")}, {"seconds": 0}, {"max_calls": True},
                       {"max_attempts": 0}, {"max_new_tokens": 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Limits(**values)

    def test_legacy_protocol_preserves_old_tool_feedback(self):
        result = self.run_agent([call("wallet.balance"), FINISH], protocol="legacy")
        self.assertEqual(result.status, "completed")
        self.assertEqual(self.backend.messages[1][-1]["role"], "user")
        self.assertEqual(json.loads(self.backend.messages[0][1]["content"])["request_text"], "Gửi tiền")

    def test_invalid_protocol_opens_no_environment(self):
        with self.assertRaisesRegex(ValueError, "unknown agent protocol"):
            self.run_agent([FINISH], protocol="invalid")
        self.assertEqual(self.factory_calls, 0)


class RuntimeTests(unittest.TestCase):
    def test_split_package_loaded_and_wrong_package_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "public_test" / "zaic_tools"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("MARKER = 'public_test'\n")
            (package.parent / "public_test_tools_catalog.json").write_text('{}')
            original_path = sys.path[:]
            saved = {k: v for k, v in sys.modules.items()
                     if k == "zaic_tools" or k.startswith("zaic_tools.")}
            for key in saved:
                del sys.modules[key]
            try:
                runtime = load_runtime(root, "public_test")
                self.assertEqual(runtime.MARKER, "public_test")
                wrong = types.ModuleType("zaic_tools.other")
                wrong.__file__ = str(root / "train" / "zaic_tools" / "other.py")
                with patch.dict(sys.modules, {"zaic_tools.other": wrong}):
                    with self.assertRaisesRegex(RuntimeError, "fresh process"):
                        load_runtime(root, "public_test")
                with self.assertRaises(ValueError):
                    load_runtime(root, "../train")
            finally:
                for key in list(sys.modules):
                    if key == "zaic_tools" or key.startswith("zaic_tools."):
                        del sys.modules[key]
                sys.modules.update(saved)
                sys.path[:] = original_path


if __name__ == "__main__":
    unittest.main()
