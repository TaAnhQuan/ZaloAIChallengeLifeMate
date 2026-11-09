"""Contact-ambiguity clarification policy and its controller hook."""
import copy
import json
from pathlib import Path
import unittest

from codes.agent.clarification_policy import ClarificationPolicy
from codes.agent.inputs import AgentRequest
from codes.agent.runner import run_sample
from tests.test_agent_runner import FINISH, Backend, Clock, call


POLICY = ClarificationPolicy.load(Path(__file__).resolve().parents[1] / "configs/clarification_policy_v1.json")
TWO_LAN = {"ok": True, "contacts": [{"id": "c_06", "name": "Lan", "phone": "0901"},
                                     {"id": "c_08", "name": "Lan", "phone": "0902"}]}


class SessionTests(unittest.TestCase):
    def test_two_same_name_contacts_make_write_ask(self):
        s = POLICY.session()
        s.observe("contacts.search", {"query": "Lan"}, TWO_LAN)
        self.assertEqual(s.check("sms.send", {"contact_id": "c_08", "content": "x"}, "write"),
                         {"tool_name": "sms.send", "params": ["contact_id"]})

    def test_exactly_one_exact_name_acts(self):
        s = POLICY.session()
        s.observe("contacts.search", {"query": "Mai"},
                  {"ok": True, "contacts": [{"id": "c_1", "name": "Mai Anh"}, {"id": "c_4", "name": "Mai"}]})
        self.assertIsNone(s.check("ewallet.transfer", {"contact_id": "c_4", "amount": 5}, "write"))

    def test_reads_and_unrelated_writes_pass(self):
        s = POLICY.session()
        s.observe("contacts.search", {"query": "Lan"}, TWO_LAN)
        self.assertIsNone(s.check("contacts.get", {"contact_id": "c_08"}, "read"))
        self.assertIsNone(s.check("sms.send", {"contact_id": "c_99", "content": "x"}, "write"))

    def test_email_list_argument_and_later_narrowing(self):
        s = POLICY.session()
        s.observe("contacts.search", {"query": "Vy"}, {"ok": True, "contacts": [
            {"id": "c_1", "name": "Vy", "email": "vy1@example.test"},
            {"id": "c_2", "name": "Vy", "email": "vy2@example.test"}]})
        self.assertEqual(s.check("email.create_draft", {"to": ["vy2@example.test"]}, "write"),
                         {"tool_name": "email.create_draft", "params": ["to"]})
        s.observe("contacts.search", {"query": "Vy"}, {"ok": True, "contacts": [
            {"id": "c_2", "name": "Vy", "email": "vy2@example.test"}]})
        self.assertIsNone(s.check("email.create_draft", {"to": ["vy2@example.test"]}, "write"))


class ContactEnv:
    def __init__(self):
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": True}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments)})
        return copy.deepcopy(TWO_LAN) if name == "contacts.search" else {"ok": True}

    def get_tool_calls(self):
        return copy.deepcopy(self.calls)

    def get_state_hash(self):
        return str(len(self.calls))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.request = AgentRequest("Nhắn Lan", {}, (), (
            {"name": "contacts.search", "kind": "read"}, {"name": "sms.send", "kind": "write"},
            {"name": "sys.ask_missing_info", "kind": "meta"}))

    def run_agent(self, policy):
        self.env = ContactEnv()
        outputs = [call("contacts.search", query="Lan"), call("sms.send", contact_id="c_08", content="hi"), FINISH]
        return run_sample("s", self.request, env_factory=lambda: self.env, backend=Backend(outputs),
                          release=False, clock=Clock(), clarification_policy=policy)

    def test_write_replaced_by_ask_and_run_stops(self):
        result = self.run_agent(POLICY)
        self.assertEqual([c["name"] for c in self.env.calls], ["contacts.search", "sys.ask_missing_info"])
        self.assertEqual(self.env.calls[1]["arguments"], {"tool_name": "sms.send", "params": ["contact_id"]})
        self.assertEqual(result.termination_reason, "clarification")
        self.assertTrue(any(e["event"] == "clarification_policy" for e in result.trace))

    def test_without_policy_the_guess_is_executed(self):
        self.run_agent(None)
        self.assertEqual([c["name"] for c in self.env.calls], ["contacts.search", "sms.send"])


if __name__ == "__main__":
    unittest.main()
