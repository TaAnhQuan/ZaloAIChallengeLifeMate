"""Agent boundary checks using synthetic records; no dataset/GPU dependencies."""
import copy
import json
import unittest
from unittest.mock import patch

from codes.agent.actions import CallAction, FinishAction, parse_action
from codes.agent.inputs import build_request, build_train_diagnostic_request


class ActionTests(unittest.TestCase):
    def test_valid_actions_preserve_vietnamese_and_argument_types(self):
        action = parse_action(' {"action":"call","name":"contacts.search",'
                              '"arguments":{"query":"Minh","limit":2,"exact":false}} ')
        self.assertIsInstance(action, CallAction)
        self.assertEqual(action.arguments, {"query": "Minh", "limit": 2, "exact": False})
        self.assertIsInstance(parse_action('{"action":"finish"}'), FinishAction)

    def test_reject_ambiguous_partial_and_nonfinite_output(self):
        outputs = [
            '[]', 'null', '{"action":"finish","name":"sms.send"}',
            '{"action":"call","name":"sms.send","arguments":null}',
            '{"action":"call","name":" ","arguments":{}}',
            '{"action":"call","name":"sms.send","arguments":{},"extra":1}',
            '{"action":"finish"} {"action":"finish"}',
            '```json\n{"action":"finish"}\n```',
            '{"action":"call","name":"sms.send","arguments":',
            '{"action":"call","action":"finish","name":"sms.send","arguments":{}}',
            '{"action":"call","name":"sms.send","arguments":{"x":1,"x":2}}',
        ]
        for number in ('NaN', 'Infinity', '-Infinity', '1e999'):
            outputs.append('{"action":"call","name":"sms.send","arguments":{"x":'
                           + number + '}}')
        for output in outputs:
            with self.subTest(output=output), self.assertRaises(ValueError):
                parse_action(output)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "id": "PRIVATE_ID", "audio": "PRIVATE_PATH", "audio_text": "GOLD_CURRENT",
            "label": {"state_hash": "GOLD_HASH"},
            "context": {
                "current_time": "2026-11-03T09:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh",
                "location": {"lat": 10.0, "lng": 106.0, "state": "DEBUG_LOCATION"},
                "user_profile": {"name": "Linh", "city": "Huế", "ref": "GOLD_PROFILE"},
                "state": "DEBUG_STATE",
                "installed_apps": {"contacts": {"tools": ["contacts.search"], "state": "HIDDEN"}},
            },
            "history": [
                {"role": "user", "audio_text": "GOLD_HISTORY_0", "audio": "HISTORY_PATH"},
                {"role": "assistant", "text": "Đã tìm thấy Minh.", "label": "GOLD_ASSISTANT",
                 "tool_calls": [{"name": "contacts.search", "arguments": {"query": "Minh"},
                                 "ref": "GOLD_CALL"}],
                 "tool_results": [{"ok": True, "contacts": [{"id": "c1", "name": "Minh"}]}]},
                {"role": "user", "audio_text": "GOLD_HISTORY_2"},
            ],
        }
        self.catalog = {"apps": [{"id": "contacts", "tools": [
            {"name": "contacts.search", "description": "Tìm liên hệ", "parameters": {
                "type": "object", "x-one-of": [["query", "phone"]],
                "properties": {"query": {"type": "string", "x-ref": "contacts.name"}}}},
            {"name": "contacts.update", "parameters": {"type": "object"}},
        ]}, {"id": "sys", "tools": [
            {"name": "sys.ask_missing_info", "parameters": {"type": "object"}},
        ]}]}
        self.texts = {0: "Tìm Minh", 2: "Gọi người đó"}

    def build(self, **kwargs):
        return build_request(self.record, request_text="Gọi Minh giúp tôi",
                             history_text=self.texts, catalog=self.catalog, **kwargs)

    def test_payload_excludes_oracles_paths_and_full_state(self):
        payload = self.build().to_payload()
        serialized = json.dumps(payload, ensure_ascii=False)
        for marker in ("PRIVATE_", "GOLD_", "DEBUG_", "HIDDEN", "HISTORY_PATH"):
            self.assertNotIn(marker, serialized)
        self.assertEqual(payload["context"]["user_profile"], {"name": "Linh", "city": "Huế"})
        self.assertEqual(payload["request_text"], "Gọi Minh giúp tôi")

    def test_explicit_tool_permissions_and_custom_constraints(self):
        tools = self.build().tools
        self.assertEqual([t["name"] for t in tools], ["contacts.search", "sys.ask_missing_info"])
        self.assertEqual(tools[0]["parameters"], self.catalog["apps"][0]["tools"][0]["parameters"])

    def test_history_indices_and_observations_preserved_without_side_effects(self):
        original = copy.deepcopy(self.record)
        with patch("builtins.open", side_effect=AssertionError("input builder must not read files")):
            history = self.build().history
        self.assertEqual([t["turn_index"] for t in history], [0, 1, 2])
        self.assertEqual(history[2]["text"], "Gọi người đó")
        self.assertEqual(history[1]["tool_results"], self.record["history"][1]["tool_results"])
        self.assertEqual(history[1]["tool_calls"], [
            {"name": "contacts.search", "arguments": {"query": "Minh"}}])
        self.assertEqual(self.record, original)

    def test_missing_or_wrong_index_never_falls_back_to_gold(self):
        for texts in ({0: "Minh"}, {0: "Minh", 1: "Gọi"}, {0: "Minh", 2: ""},
                      {0: "Minh", 2: "Gọi", 3: "extra"}, {False: "Minh", 2: "Gọi"}):
            with self.subTest(texts=texts), self.assertRaises(ValueError):
                build_request(self.record, request_text="Gọi", history_text=texts, catalog=self.catalog)

    def test_detached_input_and_payload(self):
        request = self.build()
        payload = request.to_payload()
        payload["history"][1]["tool_results"][0]["contacts"][0]["name"] = "Changed"
        self.record["history"][1]["tool_results"][0]["contacts"][0]["id"] = "changed"
        self.catalog["apps"][0]["tools"][0]["description"] = "changed"
        self.assertEqual(request.history[1]["tool_results"][0]["contacts"][0],
                         {"id": "c1", "name": "Minh"})
        self.assertEqual(request.tools[0]["description"], "Tìm liên hệ")

    def test_gold_diagnostics_restricted_to_train(self):
        request = build_train_diagnostic_request(self.record, split="train", catalog=self.catalog)
        self.assertEqual(request.request_text, "GOLD_CURRENT")
        self.assertEqual(request.history[2]["text"], "GOLD_HISTORY_2")
        for split in ("public_test", "private_test", "", "Train"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                build_train_diagnostic_request(self.record, split=split, catalog=self.catalog)

    def test_bad_catalog_and_permissions_fail_explicitly(self):
        self.catalog["apps"][0]["tools"].append(self.catalog["apps"][0]["tools"][0])
        with self.assertRaisesRegex(ValueError, "duplicate catalog"):
            self.build()
        self.catalog["apps"][0]["tools"].pop()
        self.catalog["apps"].pop()
        with self.assertRaisesRegex(ValueError, "missing sys"):
            self.build()
        self.record["context"]["installed_apps"]["contacts"]["tools"] = ["sms.send"]
        with self.assertRaisesRegex(ValueError, "invalid installed"):
            self.build()

    def test_unknown_history_role_rejected(self):
        self.record["history"][0]["role"] = "system"
        with self.assertRaisesRegex(ValueError, "unsupported historical role"):
            self.build()


if __name__ == "__main__":
    unittest.main()
