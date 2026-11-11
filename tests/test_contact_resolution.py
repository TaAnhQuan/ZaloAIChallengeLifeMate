"""Canonical contact-search queries and their controller hook."""
import copy
import unittest

from codes.agent.contact_resolution import (canonical_arguments, followup_arguments, name_similarity,
                                             needs_recovery, pick_contact)
from codes.agent.inputs import AgentRequest
from codes.agent.runner import Limits, run_sample
from tests.test_agent_runner import FINISH, Backend, Clock, call


def found(*names):
    return {"ok": True, "contacts": [{"id": f"c_{i}", "name": n} for i, n in enumerate(names)]}


class RuleTests(unittest.TestCase):
    def test_capitalises_lowercase_query_only(self):
        self.assertEqual(canonical_arguments("contacts.search", {"query": "mẹ"}), {"query": "Mẹ"})
        args = {"query": "Lan"}
        self.assertIs(canonical_arguments("contacts.search", args), args)
        self.assertEqual(canonical_arguments("contacts.search", {}), {})
        self.assertEqual(canonical_arguments("contacts.search", {"query": "0901"}), {"query": "0901"})
        self.assertEqual(canonical_arguments("sms.send", {"content": "chào"}), {"content": "chào"})

    def test_followup_uses_single_stored_name(self):
        self.assertEqual(followup_arguments("contacts.search", {"query": "Long"}, found("Anh Long")),
                         {"query": "Anh Long"})
        self.assertEqual(followup_arguments("contacts.search", {"query": "lan"}, found("Lan", "Lan")),
                         {"query": "Lan"})

    def test_no_followup_when_exact_ambiguous_empty_or_failed(self):
        self.assertIsNone(followup_arguments("contacts.search", {"query": "Lan"}, found("Lan", "Lan")))
        self.assertIsNone(followup_arguments("contacts.search", {"query": "Mai"}, found("Mai Anh", "Cô giáo Mai")))
        self.assertIsNone(followup_arguments("contacts.search", {"query": "Mai"}, found()))
        self.assertIsNone(followup_arguments("contacts.search", {"query": "Mai"}, {"ok": False, "error": "x"}))
        self.assertIsNone(followup_arguments("contacts.get", {"query": "Long"}, found("Anh Long")))


class MatcherTests(unittest.TestCase):
    BOOK = [{"name": n} for n in ("Bố", "Mẹ", "Lan", "Chị Lan", "Thằng Út", "Cô Hạnh", "Cô giáo Mai", "Sếp Dũng", "Tuấn")]

    def test_picks_through_honorifics_and_asr_noise(self):
        for query, stored in (("anh Tuấn", "Tuấn"), ("cô Mai", "Cô giáo Mai"), ("Út Phan", "Thằng Út"),
                              ("Bố Bít", "Bố"), ("Cô Hằng", "Cô Hạnh"), ("sếp dũng", "Sếp Dũng")):
            self.assertEqual(pick_contact(query, self.BOOK), stored, query)

    def test_abstains_on_ties_noise_and_numbers(self):
        for query in ("ka Lan", "mưa", "mì quảng", "0902418024", ""):
            self.assertIsNone(pick_contact(query, self.BOOK), query)

    def test_honorifics_alone_do_not_match(self):
        self.assertLess(name_similarity("anh Tuấn", "Cô Hạnh"), 0.75)

    def test_recovery_only_for_empty_name_searches(self):
        self.assertTrue(needs_recovery("contacts.search", {"query": "ka Lan"}, found()))
        self.assertFalse(needs_recovery("contacts.search", {"query": "0901 234"}, found()))
        self.assertFalse(needs_recovery("contacts.search", {"query": "Lan"}, found("Lan")))
        self.assertFalse(needs_recovery("contacts.search", {}, found()))


class ContactEnv:
    def __init__(self):
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": True}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments)})
        if name == "contacts.search":
            query = arguments.get("query", "").lower()
            return found(*[n for n in ("Anh Long", "Mẹ") if query in n.lower()])
        return {"ok": True}

    def get_tool_calls(self):
        return copy.deepcopy(self.calls)

    def get_state_hash(self):
        return str(len(self.calls))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.request = AgentRequest("Nhắn anh Long", {}, (), (
            {"name": "contacts.search", "kind": "read"}, {"name": "sms.send", "kind": "write"}))

    def run_agent(self, outputs, enabled, limits=Limits(), recovery=False):
        self.env = ContactEnv()
        self.backend = Backend(outputs)
        return run_sample("s", self.request, env_factory=lambda: self.env, backend=self.backend,
                          release=False, clock=Clock(), limits=limits, contact_canonical=enabled,
                          contact_recovery=recovery)

    def test_recovery_lists_then_searches_closest_name(self):
        result = self.run_agent([call("contacts.search", query="Lông Long"), FINISH], False, recovery=True)
        self.assertEqual([c["arguments"] for c in self.env.calls],
                         [{"query": "Lông Long"}, {}, {"query": "Anh Long"}])
        self.assertEqual([e["step"] for e in result.trace if e["event"] == "contact_canonical"], ["list", "recover"])

    def test_recovery_needs_room_for_two_calls(self):
        self.run_agent([call("contacts.search", query="Lông Long"), FINISH], False, Limits(max_calls=2), True)
        self.assertEqual(len(self.env.calls), 1)

    def test_research_with_stored_name_and_model_sees_it(self):
        result = self.run_agent([call("contacts.search", query="long"), call("sms.send", contact_id="c_0",
                                                                              content="hi"), FINISH], True)
        self.assertEqual([c["arguments"] for c in self.env.calls[:2]], [{"query": "Long"}, {"query": "Anh Long"}])
        self.assertEqual(self.env.calls[2]["name"], "sms.send")
        steps = [e["step"] for e in result.trace if e["event"] == "contact_canonical"]
        self.assertEqual(steps, ["capitalise", "research"])

    def test_off_by_default(self):
        self.run_agent([call("contacts.search", query="long"), FINISH], False)
        self.assertEqual([c["arguments"] for c in self.env.calls], [{"query": "long"}])

    def test_research_respects_call_limit(self):
        self.run_agent([call("contacts.search", query="Long"), FINISH], True, Limits(max_calls=1))
        self.assertEqual([c["arguments"] for c in self.env.calls], [{"query": "Long"}])


if __name__ == "__main__":
    unittest.main()
