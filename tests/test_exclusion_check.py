"""Exclusion check (Q6): exception triggers, row evaluation, block / audit modes and the runner hook."""
import copy
import json
from pathlib import Path
import unittest

from codes.agent.exclusion_check import (MAX_BLOCKS, ExclusionChecker, amount_exceptions, device_exceptions,
                                          negated_devices)
from codes.agent.inputs import AgentRequest
from codes.agent.runner import run_sample
from tests.test_agent_runner import FINISH, Backend, Clock, call

ROOT = Path(__file__).resolve().parents[1]
BILLS = [{"id": "bill_01", "type": "electricity", "amount": 850000, "due_date": "2026-11-20", "paid": False},
         {"id": "bill_02", "type": "water", "amount": 210000, "due_date": "2026-11-21", "paid": False},
         {"id": "bill_03", "type": "internet", "amount": 220000, "due_date": "2026-11-22", "paid": False}]
DEVICES = [{"id": "light_bedroom", "type": "light", "room": "phòng ngủ", "floor": 2, "state": {"power": "on"}},
           {"id": "ac_bedroom", "type": "climate", "room": "phòng ngủ", "floor": 2, "state": {"mode": "cool", "temperature": 26}},
           {"id": "light_office", "type": "light", "room": "phòng làm việc", "floor": 2, "state": {"power": "on"}},
           {"id": "ac_office", "type": "climate", "room": "phòng làm việc", "floor": 2, "state": {"mode": "off"}},
           {"id": "fan_living", "type": "fan", "room": "phòng khách", "floor": 1, "state": {"power": "off"}}]
TOOLS = tuple({"name": n, "kind": k, "parameters": {"type": "object", "properties": {}, "required": []}} for n, k in (
    ("bill_payment.list_bills", "read"), ("bill_payment.pay", "write"), ("smart_home.get_status", "read"),
    ("smart_home.light_set", "write"), ("smart_home.fan_set", "write"), ("smart_home.climate_set", "write")))

BILL_TEXT = "Trả bằng ngân hàng hoá đơn đến hạn trong 5 ngày tới, riêng hoá đơn nào trên 500 nghìn thì chừa ra."
LIGHT_TEXT = "Tắt hết đèn tầng hai đi, phòng nào đang bật điều hoà thì để nguyên đèn nhé."
FAN_TEXT = "Bật đèn phòng khách 30 phần trăm thôi, quạt thì đừng bật."


def request(text):
    return AgentRequest(text, {"current_time": "2026-11-14T09:00:00+07:00"}, (), TOOLS)


def checker(text, mode="block"):
    c = ExclusionChecker(request(text), mode=mode)
    c.observe("bill_payment.list_bills", {}, {"ok": True, "bills": copy.deepcopy(BILLS)})
    c.observe("smart_home.get_status", {}, {"ok": True, "devices": copy.deepcopy(DEVICES)})
    return c


class TriggerTests(unittest.TestCase):
    def test_amount_exception_needs_an_exception_word_near_the_threshold(self):
        self.assertEqual(amount_exceptions(BILL_TEXT), [("above", 500000)])
        self.assertEqual(amount_exceptions("Trừ hoá đơn trên năm trăm nghìn thì cứ để đó"), [("above", 500000)])
        self.assertEqual(amount_exceptions("Trả hết hoá đơn trên 500 nghìn cho tôi"), [])       # no exception word
        self.assertEqual(amount_exceptions("Trả hoá đơn nào quá là trong nghìn thì để đó"), [])    # ASR lost the number

    def test_decomposed_unicode_text_is_handled(self):
        import unicodedata
        nfd = unicodedata.normalize("NFD", BILL_TEXT)
        self.assertNotEqual(nfd, BILL_TEXT)
        self.assertEqual(amount_exceptions(nfd), [("above", 500000)])
        self.assertEqual(negated_devices(unicodedata.normalize("NFD", FAN_TEXT)), ["smart_home.fan_set"])

    def test_room_exception(self):
        self.assertEqual(device_exceptions(LIGHT_TEXT), ["dieu hoa"])
        self.assertEqual(device_exceptions("Tắt hết đèn tầng hai, trừ phòng nào đang mở điều hoà thì cứ để đèn"), ["dieu hoa"])
        self.assertEqual(device_exceptions("Tắt hết đèn tầng hai đi"), [])

    def test_negated_device(self):
        self.assertEqual(negated_devices(FAN_TEXT), ["smart_home.fan_set"])
        self.assertEqual(negated_devices("quạt thì khỏi bật nha"), ["smart_home.fan_set"])
        self.assertEqual(negated_devices("Bật quạt phòng khách giúp tôi"), [])


class CheckTests(unittest.TestCase):
    def test_bill_above_the_limit_is_blocked_others_pass(self):
        c = checker(BILL_TEXT)
        self.assertEqual(c.check("bill_payment.pay", {"bill_id": "bill_01", "source": "bank"})["rule"], "amount_exception")
        self.assertIsNone(c.check("bill_payment.pay", {"bill_id": "bill_02", "source": "bank"}))

    def test_light_in_a_room_with_ac_on_is_blocked(self):
        c = checker(LIGHT_TEXT)
        self.assertEqual(c.check("smart_home.light_set", {"device_id": "light_bedroom", "power": "off"})["rule"], "room_exception")
        self.assertIsNone(c.check("smart_home.light_set", {"device_id": "light_office", "power": "off"}))
        self.assertIsNone(c.check("smart_home.light_set", {"device_id": "light_bedroom", "power": "on"}))   # only switching off

    def test_negated_device_is_blocked_whatever_the_arguments(self):
        c = checker(FAN_TEXT)
        self.assertEqual(c.check("smart_home.fan_set", {"device_id": "fan_living", "power": "off"})["rule"], "negated_device")
        self.assertIsNone(c.check("smart_home.light_set", {"device_id": "light_office", "power": "on"}))

    def test_nothing_fires_without_a_trigger_or_with_reads_only(self):
        c = checker("Trả hoá đơn điện giúp tôi")
        self.assertIsNone(c.check("bill_payment.pay", {"bill_id": "bill_01", "source": "bank"}))
        self.assertIsNone(checker(BILL_TEXT).check("bill_payment.list_bills", {}))

    def test_unknown_rows_are_not_blocked(self):
        c = ExclusionChecker(request(BILL_TEXT), mode="block")          # no list observed yet
        self.assertIsNone(c.check("bill_payment.pay", {"bill_id": "bill_01", "source": "bank"}))

    def test_block_mode_stops_after_two_blocks_audit_never_counts(self):
        c = checker(FAN_TEXT, "block")
        for _ in range(MAX_BLOCKS):
            self.assertIsNotNone(c.check("smart_home.fan_set", {"device_id": "fan_living", "power": "on"}))
        self.assertIsNone(c.check("smart_home.fan_set", {"device_id": "fan_living", "power": "on"}))
        a = checker(FAN_TEXT, "audit")
        for _ in range(MAX_BLOCKS + 2):
            self.assertIsNotNone(a.check("smart_home.fan_set", {"device_id": "fan_living", "power": "on"}))

    def test_off_never_fires_and_bad_mode_is_rejected(self):
        self.assertIsNone(checker(FAN_TEXT, "off").check("smart_home.fan_set", {"device_id": "fan_living", "power": "on"}))
        with self.assertRaises(ValueError):
            ExclusionChecker(request(FAN_TEXT), mode="maybe")


class BillEnv:
    def __init__(self):
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": True}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments)})
        if name == "bill_payment.list_bills":
            return {"ok": True, "bills": copy.deepcopy(BILLS)}
        return {"ok": True}

    def get_tool_calls(self):
        return copy.deepcopy(self.calls)

    def get_state_hash(self):
        return "0" * 64


class RunnerTests(unittest.TestCase):
    OUTPUTS = [call("bill_payment.list_bills"), call("bill_payment.pay", bill_id="bill_01", source="bank"),
               call("bill_payment.pay", bill_id="bill_02", source="bank"), FINISH]

    def run_agent(self, mode):
        self.env, self.backend = BillEnv(), Backend(list(self.OUTPUTS))
        return run_sample("s", request(BILL_TEXT), env_factory=lambda: self.env, backend=self.backend, release=False,
                          clock=Clock(), exclusion_check=mode)

    def test_block_refuses_the_excluded_bill_and_the_model_continues(self):
        result = self.run_agent("block")
        self.assertEqual([c["arguments"].get("bill_id") for c in self.env.calls[1:]], ["bill_02"])
        self.assertEqual([e["rule"] for e in result.trace if e["event"] == "exclusion_check"], ["amount_exception"])
        self.assertTrue(any("excluded_by_request" in m["content"] for m in self.backend.messages[-1]))

    def test_audit_logs_but_executes_everything(self):
        result = self.run_agent("audit")
        self.assertEqual([c["arguments"].get("bill_id") for c in self.env.calls[1:]], ["bill_01", "bill_02"])
        self.assertEqual(len([e for e in result.trace if e["event"] == "exclusion_check"]), 1)

    def test_off_is_the_old_behaviour(self):
        result = self.run_agent("off")
        self.assertEqual([c["arguments"].get("bill_id") for c in self.env.calls[1:]], ["bill_01", "bill_02"])
        self.assertFalse([e for e in result.trace if e["event"] == "exclusion_check"])


@unittest.skipUnless((ROOT / "data/train/train.jsonl").exists(), "organizer data not present")
class PoolTests(unittest.TestCase):
    def test_gold_calls_are_never_blocked(self):
        from codes.evaluation.exclusion_check_eval import load, pool_check
        tools, records = load()
        ids = json.loads((ROOT / "splits/train_ids.json").read_text(encoding="utf-8"))["ids"]
        stats, false_blocks = pool_check(tools, records, ids)
        self.assertEqual(false_blocks, [])
        self.assertGreater(stats["active"], 20)


if __name__ == "__main__":
    unittest.main()
