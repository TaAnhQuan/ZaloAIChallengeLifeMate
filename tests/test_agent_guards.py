"""Observation provenance and retry behavior without organizer state access."""
import unittest

from codes.agent.guards import ActionGuard, reference_values
from codes.agent.inputs import AgentRequest
from codes.agent.runner import run_sample
from tests.test_agent_runner import Backend, Env, FINISH, call


TOOLS = (
    {"name": "contacts.search", "kind": "read", "parameters": {}},
    {"name": "sms.send", "kind": "write", "parameters": {"properties": {
        "contact_id": {"x-ref": "contacts.contacts"}}}},
    {"name": "wallet.pay", "kind": "write", "parameters": {}},
    {"name": "wallet.balance", "kind": "read", "parameters": {}},
    {"name": "weather.read", "kind": "read", "parameters": {}},
    {"name": "notes.append", "kind": "write", "parameters": {"properties": {
        "note_id": {"x-ref": "notes.notes"}}}},
)


def request(text="Gửi cho Lan", history=()):
    return AgentRequest(text, {}, history, TOOLS)


class GuardTests(unittest.TestCase):
    def test_unseen_and_person_name_rejected(self):
        g = ActionGuard(request())
        for value in ("c_01", "Lan"):
            d = g.check("sms.send", {"contact_id": value})
            self.assertFalse(d["ok"])
            self.assertIn("contacts.search", d["issues"][0]["lookup_tools"])

    def test_explicit_literal(self):
        for text, value in (("Gửi cho c_01", "c_01"), ("mã: 'ABC'", "ABC")):
            self.assertTrue(ActionGuard(request(text)).check("sms.send", {"contact_id": value})["ok"])

    def test_result_collections_and_cross_app_contact(self):
        g = ActionGuard(request())
        g.observe("contacts.search", {}, {"ok": True, "contacts": [{"id": "c_01", "tags": ["Lan"]}]})
        g.observe("sms.read_recent", {}, {"ok": True, "messages": [{"contact_id": "c_02"}]})
        g.observe("phone.recent_calls", {}, {"ok": True, "calls": [{"contact": {"id": "c_03"}}]})
        for value in ("c_01", "c_02", "c_03"):
            self.assertTrue(g.check("sms.send", {"contact_id": value})["ok"])
        self.assertFalse(g.check("sms.send", {"contact_id": "Lan"})["ok"])

    def test_namespace_isolation(self):
        g = ActionGuard(request())
        g.observe("notes.list", {}, {"ok": True, "notes": [{"id": "note_01"}]})
        self.assertFalse(g.check("sms.send", {"contact_id": "note_01"})["ok"])

    def test_ambiguous_collection_labels_stay_in_producing_app(self):
        tools = tuple({"name": app + ".update", "kind": "write", "parameters": {
            "properties": {"item_id": {"x-ref": app + ".items"}}}} for app in ("shopping", "inventory"))
        g = ActionGuard(AgentRequest("Update", {}, (), tools))
        g.observe("shopping.list", {}, {"ok": True, "items": [{"id": "item_01"}]})
        self.assertTrue(g.check("shopping.update", {"item_id": "item_01"})["ok"])
        self.assertFalse(g.check("inventory.update", {"item_id": "item_01"})["ok"])

    def test_failed_results_do_not_ground_arguments(self):
        g = ActionGuard(request())
        g.observe("sms.send", {"contact_id": "c_01"}, {"ok": True, "done": False})
        g.observe("contacts.search", {}, {"ok": False, "contacts": [{"id": "c_01"}]})
        self.assertFalse(g.check("sms.send", {"contact_id": "c_01"})["ok"])

    def test_historical_creation_and_successful_reference(self):
        history = ({"role": "assistant", "tool_calls": [
            {"name": "notes.create", "arguments": {}},
            {"name": "sms.send", "arguments": {"contact_id": "c_01"}}],
            "tool_results": [{"ok": True, "id": "note_01"}, {"ok": True, "done": True}]},)
        # Historical tool can be currently unavailable. Creation evidence needs
        # known write metadata; currently installed notes.append is sufficient
        # only for named collections, so add creator metadata to this fixture.
        r = request(history=history)
        r = AgentRequest(r.request_text, r.context, r.history, r.tools + (
            {"name": "notes.create", "kind": "write", "parameters": {}},))
        g = ActionGuard(r)
        self.assertTrue(g.check("notes.append", {"note_id": "note_01"})["ok"])
        self.assertTrue(g.check("sms.send", {"contact_id": "c_01"})["ok"])

    def test_stalled_retry_requires_new_relevant_observation(self):
        g = ActionGuard(request())
        args = {"amount": 200}
        g.observe("wallet.balance", {}, {"ok": True, "balance": 100})
        g.observe("wallet.pay", args, {"ok": True, "done": False})
        self.assertFalse(g.check("wallet.pay", args)["ok"])
        g.observe("wallet.balance", {}, {"ok": True, "balance": 100})
        g.observe("weather.read", {}, {"ok": True, "temperature": 30})
        self.assertFalse(g.check("wallet.pay", args)["ok"])
        g.observe("wallet.balance", {}, {"ok": True, "balance": 300})
        self.assertTrue(g.check("wallet.pay", args)["ok"])

    def test_successful_repetitions_allowed(self):
        g = ActionGuard(request())
        g.observe("wallet.pay", {"amount": 10}, {"ok": True, "done": True})
        self.assertTrue(g.check("wallet.pay", {"amount": 10})["ok"])

    def test_historical_failure_does_not_block_new_attempt(self):
        g = ActionGuard(request(history=({"role": "assistant", "tool_calls": [
            {"name": "wallet.pay", "arguments": {"amount": 10}}],
            "tool_results": [{"ok": True, "done": False}]},)))
        self.assertTrue(g.check("wallet.pay", {"amount": 10})["ok"])

    def test_nested_reference_walker(self):
        schema = {"properties": {"rows": {"items": {"properties": {
            "id": {"x-ref": "contacts.contacts"}}}}}}
        self.assertEqual(list(reference_values(schema, {"rows": [{"id": "c_01"}]})),
                         [("rows[0].id", "contacts.contacts", "c_01")])

    def test_enforcement_keeps_rejected_actions_out_of_log(self):
        env = Env()
        result = run_sample("fixture", request(), env_factory=lambda: env, release=False,
                            backend=Backend([call("sms.send", contact_id="c_01"), FINISH]),
                            guard_mode="enforce")
        self.assertEqual(result.submission["tool_calls"], [])
        self.assertEqual(result.termination_reason, "finish")
        self.assertTrue(any(e["event"] == "guard" for e in result.trace))

    def test_audit_records_without_changing_execution(self):
        env = Env()
        result = run_sample("fixture", request(), env_factory=lambda: env, release=False,
                            backend=Backend([call("sms.send", contact_id="c_01"), FINISH]),
                            guard_mode="audit")
        self.assertEqual(len(result.submission["tool_calls"]), 1)

    def test_failed_actual_write_executes_once(self):
        env = Env(business_failure=True)
        result = run_sample("fixture", request(), env_factory=lambda: env, release=False,
                            backend=Backend([call(amount=200), call(amount=200), FINISH]),
                            guard_mode="enforce")
        self.assertEqual(len(result.submission["tool_calls"]), 1)


if __name__ == "__main__":
    unittest.main()
