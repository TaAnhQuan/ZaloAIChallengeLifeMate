"""Per-request demonstrations from a training-pool bank (codes/agent/demo_retrieval.py)."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from codes.agent.demo_retrieval import KIND, DemonstrationBank, load_bank, load_mix
from codes.agent.demonstrations import Demonstrations, load_demonstrations
from codes.agent.prompts import build_messages


def example(sid, text, tool, padding=0):
    steps = [{"action": {"action": "call", "name": tool, "arguments": {"x": "y" * padding}}, "observation": {"ok": True}},
             {"action": {"action": "finish"}}]
    return {"source_id": sid, "payload": {"request_text": text, "context": {}, "history": [], "steps": steps}}


EXAMPLES = [
    example("train_0001", "đặt báo thức sáu giờ sáng mai", "alarm.create"),
    example("train_0002", "nhắc tôi mua sữa lúc năm giờ chiều", "reminders.create"),
    example("train_0003", "đặt báo thức bảy giờ tối nay", "alarm.create"),
    example("train_0004", "gọi xe về nhà", "ride_hailing.book"),
]


def request(text, tools=("alarm.create", "reminders.create", "ride_hailing.book")):
    return SimpleNamespace(request_text=text, tools=tuple({"name": t} for t in (*tools, "sys.ask_missing_info")))


class DemoRetrievalTests(unittest.TestCase):
    def test_similar_examples_first_and_most_similar_last(self):
        chosen = DemonstrationBank(EXAMPLES, k=2).select(request("đặt báo thức sáu giờ sáng"))
        self.assertEqual(chosen.source_ids, ("train_0003", "train_0001"))
        self.assertEqual(chosen.examples[-1]["request_text"], "đặt báo thức sáu giờ sáng mai")

    def test_only_examples_whose_tools_are_installed(self):
        chosen = DemonstrationBank(EXAMPLES, k=4).select(request("đặt báo thức sáu giờ", tools=("reminders.create",)))
        self.assertEqual(chosen.source_ids, ("train_0002",))

    def test_character_budget_and_k(self):
        examples = EXAMPLES + [example("train_0005", "đặt báo thức sáu giờ sáng mai nhé", "alarm.create", padding=5000)]
        bank = DemonstrationBank(examples, k=3, char_budget=1000)
        chosen = bank.select(request("đặt báo thức sáu giờ sáng mai nhé"))
        self.assertNotIn("train_0005", chosen.source_ids)
        self.assertLessEqual(len(chosen.source_ids), 3)

    def test_no_overlap_falls_back_to_short_installed_examples(self):
        chosen = DemonstrationBank(EXAMPLES, k=1).select(request("xyz", tools=("ride_hailing.book",)))
        self.assertEqual(chosen.source_ids, ("train_0004",))

    def test_deterministic(self):
        bank = DemonstrationBank(EXAMPLES, k=3)
        self.assertEqual(bank.select(request("đặt báo thức")).source_ids, bank.select(request("đặt báo thức")).source_ids)

    def test_loader_checks_kind_and_excluded_ids(self):
        document = {"version": 1, "kind": KIND, "source_split": "train", "examples": EXAMPLES, "k": 2}
        self.assertEqual(load_bank(document).k, 2)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            load_bank(document, excluded_ids={"train_0002"})
        with self.assertRaises(ValueError):
            load_bank({**document, "kind": "static"})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank.json"
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
            self.assertIsInstance(load_demonstrations(path, excluded_ids={"train_0099"}), DemonstrationBank)

    def test_mix_keeps_static_examples_first(self):
        fixed = Demonstrations(("train_0900",), (EXAMPLES[3]["payload"],))
        chosen = DemonstrationBank(EXAMPLES[:3], k=1, fixed=fixed).select(request("đặt báo thức sáu giờ sáng mai"))
        self.assertEqual(chosen.source_ids, ("train_0900", "train_0001"))
        with self.assertRaisesRegex(ValueError, "also in the bank"):
            DemonstrationBank(EXAMPLES, fixed=Demonstrations(("train_0004",), (EXAMPLES[3]["payload"],)))

    def test_mix_file_loads_both_parts_and_checks_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "bank.json").write_text(json.dumps({"version": 1, "kind": KIND, "source_split": "train",
                                                        "examples": EXAMPLES[:3]}, ensure_ascii=False), encoding="utf-8")
            (root / "fixed.json").write_text(json.dumps({"version": 1, "source_split": "train", "examples": [
                {**EXAMPLES[3], "source_id": "train_0900"}]}, ensure_ascii=False), encoding="utf-8")
            mix = {"version": 1, "kind": "retrieval_mix", "fixed": "fixed.json", "bank": "bank.json", "k": 2}
            bank = load_mix(mix, root=root)
            self.assertEqual((bank.k, bank.fixed.source_ids), (2, ("train_0900",)))
            with self.assertRaisesRegex(ValueError, "overlaps"):
                load_mix(mix, root=root, excluded_ids={"train_0900"})
            with self.assertRaises(ValueError):
                load_mix({**mix, "extra": 1}, root=root)

    def test_prompt_contains_the_selected_examples_only(self):
        payload = {"request_text": "đặt báo thức sáu giờ sáng", "context": {}, "history": [],
                   "tools": [{"name": "alarm.create"}, {"name": "sys.ask_missing_info"}]}
        current = SimpleNamespace(request_text=payload["request_text"], tools=tuple(payload["tools"]),
                                  to_payload=lambda: json.loads(json.dumps(payload)))
        system = build_messages(current, demonstrations=DemonstrationBank(EXAMPLES, k=1))[0]["content"]
        self.assertIn("sáu giờ sáng mai", system)
        self.assertNotIn("mua sữa", system)


class AmbiguityRuleTests(unittest.TestCase):
    def test_rule_is_added_to_rule_3_only_when_enabled(self):
        from codes.agent.prompts import AMBIGUITY_RULE, RULE3_END
        payload = {"request_text": "tắt cái máy dưới bếp", "context": {}, "history": [], "tools": [{"name": "a.b"}]}
        current = SimpleNamespace(request_text=payload["request_text"], tools=tuple(payload["tools"]),
                                  to_payload=lambda: json.loads(json.dumps(payload)))
        off = build_messages(current)[0]["content"]
        on = build_messages(current, ask_when_ambiguous=True)[0]["content"]
        self.assertNotIn(AMBIGUITY_RULE, off)
        self.assertIn(RULE3_END + AMBIGUITY_RULE + "4.", on)


if __name__ == "__main__":
    unittest.main()
