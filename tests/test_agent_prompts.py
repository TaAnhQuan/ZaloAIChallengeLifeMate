"""Conversation boundaries and lossless schema/history packing."""
import json
import unittest

from codes.agent.inputs import AgentRequest
from codes.agent.prompts import build_messages, feedback_message, tool_message


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.request = AgentRequest("Gửi 50 nghìn cho người vừa tìm được.",
            {"current_time": "2026-11-04T12:00:00+07:00"},
            ({"role": "user", "turn_index": 0, "text": "Tìm Minh"},
             {"role": "assistant", "turn_index": 1, "text": "Tìm thấy Minh.",
              "tool_calls": [{"name": "contacts.search", "arguments": {"query": "Minh"}}],
              "tool_results": [{"contacts": [{"id": "c1", "name": "Minh"}]}]}),
            ({"name": "wallet.pay", "parameters": {"x-one-of": [["contact_id", "phone"]],
               "properties": {"contact_id": {"type": "string", "x-ref": "contacts.id"}}}},))

    def test_current_request_is_last_user_message(self):
        messages = build_messages(self.request)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], "CURRENT_REQUEST\n" + self.request.request_text)
        self.assertNotIn("SCHEMAS", messages[-1]["content"])
        self.assertIn("SCHEMAS", messages[0]["content"])

    def test_schemas_and_historical_observations_remain_lossless(self):
        messages = build_messages(self.request)
        schemas = json.loads(messages[0]["content"].split("\nSCHEMAS\n", 1)[1])
        self.assertEqual(schemas, list(self.request.tools))
        for message, turn in zip(messages[1:-1], self.request.history):
            self.assertEqual(json.loads(message["content"].split("\n", 1)[1]), turn)
            self.assertNotIn("tool_calls", message)  # history is contextual text, never a new call

    def test_feedback_is_explicitly_controller_data(self):
        feedback = feedback_message({"ok": False, "error": "missing amount"})
        self.assertEqual(feedback["role"], "user")
        self.assertTrue(feedback["content"].startswith("CONTROLLER_FEEDBACK"))
        self.assertEqual(json.loads(feedback["content"].split("\n", 1)[1])["error"], "missing amount")

    def test_tool_results_use_tool_role_and_preserve_values(self):
        result = {"ok": True, "done": False, "contacts": [{"id": "c1"}]}
        message = tool_message("contacts.search", result)
        self.assertEqual(message["role"], "tool")
        self.assertEqual(json.loads(message["content"])["result"], result)


if __name__ == "__main__":
    unittest.main()
