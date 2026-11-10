"""Optional-argument drop policy: building from the training pool and applying in the controller."""
import unittest

from codes.agent.argument_policy import ArgumentPolicy
from codes.agent.inputs import AgentRequest
from codes.agent.runner import run_sample
from codes.evaluation.argument_policy_build import build
from tests.test_agent_runner import FINISH, Backend, Clock, Env, call


POLICY = ArgumentPolicy({"version": 1, "drop": {"wallet.pay": ["note", "amount"], "wallet.balance": ["currency"]}})


class PolicyTests(unittest.TestCase):
    def test_drops_listed_optional_keys_only(self):
        reduced, dropped = POLICY.apply("wallet.pay", {"amount": 5, "note": "x", "to": "a"}, required=("amount",))
        self.assertEqual(reduced, {"amount": 5, "to": "a"})
        self.assertEqual(dropped, ["note"])

    def test_untouched_when_nothing_listed(self):
        args = {"amount": 5}
        self.assertEqual(POLICY.apply("other.tool", args), (args, []))
        self.assertEqual(POLICY.apply("wallet.pay", args, required=("amount",)), (args, []))

    def test_rejects_bad_documents(self):
        with self.assertRaises(ValueError):
            ArgumentPolicy({"version": 2, "drop": {}})
        with self.assertRaises(ValueError):
            ArgumentPolicy({"version": 1, "drop": {"t": "key"}})


class BuildTests(unittest.TestCase):
    def test_uses_pool_only_and_respects_thresholds(self):
        catalog = {"apps": [{"tools": [
            {"name": "r.create", "parameters": {"properties": {"content": {}, "repeat": {}, "time": {}},
                                                "required": ["content"]}},
            {"name": "rare.tool", "parameters": {"properties": {"opt": {}}, "required": []}}]}]}
        records = [{"id": f"p{i}", "label": {"tool_calls": [
            {"name": "r.create", "arguments": {"content": "a", "time": "t"} if i else {"content": "a"}}]}}
            for i in range(10)]
        # Outside the pool: would push 'repeat' above the threshold if it were read.
        records += [{"id": f"v{i}", "label": {"tool_calls": [
            {"name": "r.create", "arguments": {"content": "a", "repeat": "once"}}]}} for i in range(10)]
        records += [{"id": "p_rare", "label": {"tool_calls": [{"name": "rare.tool", "arguments": {}}]}}]
        pool = {f"p{i}" for i in range(10)} | {"p_rare"}
        drop, evidence = build(records, pool, catalog, max_rate=0.05, min_calls=10)
        self.assertEqual(drop, {"r.create": ["repeat"]})  # time used in 9/10; rare.tool below min_calls
        self.assertEqual(evidence[0]["gold_calls"], 10)

    def test_read_tools_use_their_own_threshold(self):
        catalog = {"apps": [{"tools": [
            {"name": "cal.list", "kind": "read", "parameters": {"properties": {"date": {}}, "required": []}},
            {"name": "cal.create", "kind": "write", "parameters": {"properties": {"note": {}}, "required": []}}]}]}
        # Each key is used in 2 of 10 calls: below the read threshold, above the write threshold.
        records = [{"id": f"p{i}", "label": {"tool_calls": [
            {"name": "cal.list", "arguments": {"date": "d"} if i < 2 else {}},
            {"name": "cal.create", "arguments": {"note": "n"} if i < 2 else {}}]}} for i in range(10)]
        pool = {f"p{i}" for i in range(10)}
        drop, _ = build(records, pool, catalog, max_rate=0.05, min_calls=10, read_max_rate=0.3)
        self.assertEqual(drop, {"cal.list": ["date"]})
        drop, _ = build(records, pool, catalog, max_rate=0.05, min_calls=10)
        self.assertEqual(drop, {})


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.request = AgentRequest("Trả tiền", {}, (), (
            {"name": "wallet.pay", "parameters": {"required": ["amount"]}}, {"name": "wallet.balance"}))
        self.env = Env()

    def run_agent(self, outputs, policy):
        return run_sample("s", self.request, env_factory=lambda: self.env, backend=Backend(outputs),
                          release=False, clock=Clock(), argument_policy=policy)

    def test_optional_key_dropped_before_call(self):
        result = self.run_agent([call(amount=30, note="tiền ăn"), FINISH], POLICY)
        self.assertEqual(self.env.calls, [{"name": "wallet.pay", "arguments": {"amount": 30}}])
        event = next(e for e in result.trace if e["event"] == "argument_policy")
        self.assertEqual((event["dropped"], event["applied"]), (["note"], True))

    def test_required_key_never_dropped(self):
        self.run_agent([call(amount=30), FINISH], POLICY)
        self.assertEqual(self.env.calls, [{"name": "wallet.pay", "arguments": {"amount": 30}}])

    def test_keeps_original_when_reduced_call_is_invalid(self):
        class StrictEnv(Env):
            def validate(self, name, arguments):
                self.validations.append((name, arguments))
                return {"ok": name != "wallet.balance" or "currency" in arguments}
        self.env = StrictEnv()
        result = self.run_agent([call("wallet.balance", currency="VND"), FINISH], POLICY)
        self.assertEqual(self.env.calls, [{"name": "wallet.balance", "arguments": {"currency": "VND"}}])
        event = next(e for e in result.trace if e["event"] == "argument_policy")
        self.assertFalse(event["applied"])

    def test_no_policy_is_unchanged_behaviour(self):
        result = self.run_agent([call(amount=30, note="x"), FINISH], None)
        self.assertEqual(self.env.calls, [{"name": "wallet.pay", "arguments": {"amount": 30, "note": "x"}}])
        self.assertFalse(any(e["event"] == "argument_policy" for e in result.trace))


if __name__ == "__main__":
    unittest.main()
