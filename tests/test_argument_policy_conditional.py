"""Argument policy version 2: request-conditional keep_if_request / drop_if_request rules (Q2)."""
import json
from pathlib import Path
import unicodedata
import unittest

from codes.agent.argument_policy import ArgumentPolicy
from codes.agent.inputs import AgentRequest
from codes.agent.runner import run_sample
from tests.test_agent_runner import FINISH, Backend, Clock, Env, call


DOC = {"version": 2,
       "drop": {"calendar.list_events": ["date_from", "date_to"], "contacts.search": []},
       "keep_if_request": {"calendar.list_events": {"keys": ["date_from", "date_to"], "pattern": "(có lịch|xem lịch)"}},
       "drop_if_request": {"contacts.search": {"keys": ["query"], "pattern": "(email|thư\\b)"}}}
POLICY = ArgumentPolicy(DOC)
DATES = {"date_from": "2026-11-23", "date_to": "2026-11-23"}


class ConditionalTests(unittest.TestCase):
    def test_keep_if_request_keeps_keys_the_base_list_drops(self):
        kept, dropped = POLICY.apply("calendar.list_events", dict(DATES), (), "Hôm nay anh có lịch gì không em?")
        self.assertEqual((kept, dropped), (DATES, []))
        reduced, dropped = POLICY.apply("calendar.list_events", dict(DATES), (), "Huỷ lịch họp team giúp anh")
        self.assertEqual((reduced, dropped), ({}, ["date_from", "date_to"]))

    def test_drop_if_request_drops_the_key_only_when_it_matches(self):
        args = {"query": "Lan"}
        self.assertEqual(POLICY.apply("contacts.search", args, (), "Soạn email gửi chị Lan"), ({}, ["query"]))
        self.assertEqual(POLICY.apply("contacts.search", args, (), "Gọi cho chị Lan giúp em"), (args, []))

    def test_required_keys_are_never_dropped_by_a_conditional_rule(self):
        self.assertEqual(POLICY.apply("contacts.search", {"query": "Lan"}, ("query",), "gửi email"), ({"query": "Lan"}, []))

    def test_matching_is_case_insensitive_and_nfc_normalised(self):
        text = unicodedata.normalize("NFD", "Soạn THƯ nháp cho chị Lan")
        self.assertEqual(POLICY.apply("contacts.search", {"query": "Lan"}, (), text)[1], ["query"])

    def test_without_request_text_conditional_rules_do_not_fire(self):
        self.assertEqual(POLICY.apply("calendar.list_events", dict(DATES))[1], ["date_from", "date_to"])
        self.assertEqual(POLICY.apply("contacts.search", {"query": "Lan"})[1], [])

    def test_fired_names_the_rules_for_the_trace(self):
        self.assertEqual(POLICY.fired("calendar.list_events", "xem lịch hôm nay"), ["keep_if_request"])
        self.assertEqual(POLICY.fired("contacts.search", "soạn email"), ["drop_if_request"])
        self.assertEqual(POLICY.fired("contacts.search", "gọi anh Nam"), [])

    def test_version_1_files_are_unchanged_and_reject_conditional_fields(self):
        v1 = ArgumentPolicy({"version": 1, "drop": {"wallet.pay": ["note"]}})
        self.assertEqual(v1.apply("wallet.pay", {"note": "x"}, (), "email"), ({}, ["note"]))
        self.assertEqual(v1.fired("wallet.pay", "email"), [])
        with self.assertRaises(ValueError):
            ArgumentPolicy({"version": 1, "drop": {}, "keep_if_request": {}})

    def test_bad_conditional_rules_are_rejected(self):
        for bad in ({"t": {"keys": [], "pattern": "x"}}, {"t": {"keys": ["k"]}}, {"t": "k"}, []):
            with self.assertRaises(ValueError):
                ArgumentPolicy({"version": 2, "drop": {}, "drop_if_request": bad})

    def test_shipped_v3_config_extends_v2(self):
        v2 = json.loads(Path("configs/argument_policy_v2.json").read_text(encoding="utf-8"))["drop"]
        v3 = ArgumentPolicy.load("configs/argument_policy_v3.json")
        for tool, keys in v2.items():
            self.assertTrue(set(keys) <= v3.drop.get(tool, frozenset()), tool)
        self.assertIn("note", v3.drop["ewallet.transfer"])
        self.assertEqual(v3.keep_if["calendar.list_events"][0], frozenset({"date_from", "date_to"}))
        self.assertEqual(v3.drop_if, {})                       # the e-mail rule is left out of the recommended v3

    def test_experimental_file_adds_the_email_rule(self):
        experimental = ArgumentPolicy.load("configs/argument_policy_v3_contacts_email.json")
        self.assertEqual(experimental.drop_if["contacts.search"][0], frozenset({"query"}))
        self.assertEqual(experimental.keep_if.keys(), ArgumentPolicy.load("configs/argument_policy_v3.json").keep_if.keys())


class ControllerTests(unittest.TestCase):
    def run_agent(self, request_text, outputs, policy=POLICY):
        self.env = Env()
        request = AgentRequest(request_text, {}, (), ({"name": "calendar.list_events", "parameters": {"required": []}},
                                                      {"name": "contacts.search", "parameters": {"required": []}}))
        return run_sample("s", request, env_factory=lambda: self.env, backend=Backend(outputs), release=False,
                          clock=Clock(), argument_policy=policy)

    def test_date_filter_is_kept_for_a_schedule_question_and_traced(self):
        result = self.run_agent("Mai anh có lịch gì không em", [call("calendar.list_events", **DATES), FINISH])
        self.assertEqual(self.env.calls, [{"name": "calendar.list_events", "arguments": DATES}])
        event = next(e for e in result.trace if e["event"] == "argument_policy")
        self.assertEqual((event["dropped"], event["rules"]), ([], ["keep_if_request"]))

    def test_date_filter_is_dropped_for_an_edit_request(self):
        result = self.run_agent("Huỷ lịch họp mai giúp anh", [call("calendar.list_events", **DATES), FINISH])
        self.assertEqual(self.env.calls, [{"name": "calendar.list_events", "arguments": {}}])
        event = next(e for e in result.trace if e["event"] == "argument_policy")
        self.assertEqual((event["dropped"], event["applied"]), (["date_from", "date_to"], True))

    def test_query_is_dropped_for_an_email_request(self):
        result = self.run_agent("Soạn email nháp gửi chị Lan", [call("contacts.search", query="Lan"), FINISH])
        self.assertEqual(self.env.calls, [{"name": "contacts.search", "arguments": {}}])
        self.assertEqual(next(e for e in result.trace if e["event"] == "argument_policy")["rules"], ["drop_if_request"])

    def test_no_policy_is_unchanged_behaviour(self):
        self.run_agent("Soạn email nháp gửi chị Lan", [call("contacts.search", query="Lan"), FINISH], None)
        self.assertEqual(self.env.calls, [{"name": "contacts.search", "arguments": {"query": "Lan"}}])


if __name__ == "__main__":
    unittest.main()
