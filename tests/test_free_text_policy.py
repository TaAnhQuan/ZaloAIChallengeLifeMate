"""Free-text policy: stripping a leading command stem from short free-text arguments (Q3)."""
import json
from pathlib import Path
import unittest

from codes.agent.free_text_policy import FreeTextPolicy, strip_command_stem
from codes.agent.inputs import AgentRequest
from codes.agent.runner import run_sample
from tests.test_agent_runner import FINISH, Backend, Clock, Env, call


POLICY = FreeTextPolicy({"version": 1, "strip_command_stem": {"reminders.create": ["content"], "tasks.add": ["title"]}})


class StripTests(unittest.TestCase):
    def test_strips_leading_stems(self):
        cases = {
            "Nhắc uống thuốc theo đơn": "uống thuốc theo đơn",
            "nhắc tôi mang laptop": "mang laptop",
            "Nhắc chị đổ xăng": "đổ xăng",
            "nhớ phải gọi anh Lộc": "gọi anh Lộc",
            "Thêm việc kiểm tra cuộn ruy băng": "kiểm tra cuộn ruy băng",
            "tạo công việc là rà phụ lục": "rà phụ lục",
        }
        for value, expected in cases.items():
            self.assertEqual(strip_command_stem(value), expected, value)

    def test_unchanged_when_no_stem_or_nothing_would_remain(self):
        for value in ("mang laptop", "Đổ xăng", "nhắc", "Nhắc tôi", "thêm việc", "nhắcnhở bạn", "Kiểm tra lại nhà cửa"):
            self.assertEqual(strip_command_stem(value), value, value)

    def test_only_a_leading_stem_is_removed(self):
        self.assertEqual(strip_command_stem("gọi anh Lộc nhắc tôi sau"), "gọi anh Lộc nhắc tôi sau")

    def test_training_pool_gold_values_are_untouched(self):
        pool = Path(".runtime/q3_pool_rows.json")
        if not pool.exists():
            self.skipTest("training-pool analysis file not present")
        rows = json.loads(pool.read_text(encoding="utf-8"))
        values = [v for key in ("reminders.create.content", "tasks.add.title") for _, v, _ in rows[key]]
        self.assertGreater(len(values), 100)
        self.assertEqual([v for v in values if strip_command_stem(v) != v], [])


class PolicyTests(unittest.TestCase):
    def test_applies_only_to_listed_keys_and_never_mutates_the_input(self):
        args = {"content": "Nhắc uống thuốc", "time": "2026-11-24T09:00:00+07:00"}
        new, changed = POLICY.apply("reminders.create", args)
        self.assertEqual((new["content"], changed), ("uống thuốc", ["content"]))
        self.assertEqual(args["content"], "Nhắc uống thuốc")
        other = {"content": "Nhắc uống thuốc"}
        self.assertEqual(POLICY.apply("sms.send", other), (other, []))
        self.assertEqual(POLICY.apply("tasks.add", {"title": 5}), ({"title": 5}, []))

    def test_rejects_bad_documents(self):
        with self.assertRaises(ValueError):
            FreeTextPolicy({"version": 2, "strip_command_stem": {}})
        with self.assertRaises(ValueError):
            FreeTextPolicy({"version": 1, "strip_command_stem": {"t": "key"}})

    def test_shipped_config_loads(self):
        policy = FreeTextPolicy.load("configs/free_text_policy_v1.json")
        self.assertEqual(policy.keys, {"reminders.create": ("content",), "tasks.add": ("title",)})


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.request = AgentRequest("Nhắc tôi uống thuốc", {}, (), (
            {"name": "reminders.create", "parameters": {"required": ["content"]}},))
        self.env = Env()

    def run_agent(self, outputs, policy):
        return run_sample("s", self.request, env_factory=lambda: self.env, backend=Backend(outputs),
                          release=False, clock=Clock(), free_text_policy=policy)

    def test_stem_removed_before_the_call(self):
        result = self.run_agent([call("reminders.create", content="Nhắc uống thuốc"), FINISH], POLICY)
        self.assertEqual(self.env.calls, [{"name": "reminders.create", "arguments": {"content": "uống thuốc"}}])
        event = next(e for e in result.trace if e["event"] == "free_text_policy")
        self.assertEqual((event["changed"], event["applied"]), (["content"], True))

    def test_keeps_original_when_the_edited_call_is_invalid(self):
        class StrictEnv(Env):
            def validate(self, name, arguments):
                self.validations.append((name, arguments))
                return {"ok": arguments.get("content", "").startswith("Nhắc")}
        self.env = StrictEnv()
        result = self.run_agent([call("reminders.create", content="Nhắc uống thuốc"), FINISH], POLICY)
        self.assertEqual(self.env.calls, [{"name": "reminders.create", "arguments": {"content": "Nhắc uống thuốc"}}])
        self.assertFalse(next(e for e in result.trace if e["event"] == "free_text_policy")["applied"])

    def test_no_policy_is_unchanged_behaviour(self):
        result = self.run_agent([call("reminders.create", content="Nhắc uống thuốc"), FINISH], None)
        self.assertEqual(self.env.calls, [{"name": "reminders.create", "arguments": {"content": "Nhắc uống thuốc"}}])
        self.assertFalse(any(e["event"] == "free_text_policy" for e in result.trace))


if __name__ == "__main__":
    unittest.main()
