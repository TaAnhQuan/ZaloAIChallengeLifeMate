"""ID row selection (Q4): ranker cues, row store, lookup rule, consistency check and the runner hooks."""
import copy
import json
from pathlib import Path
import unittest

from codes.agent.id_selection import IdCues, IdLookupPolicy, IdSelector, fold, matches, score_rows
from codes.agent.inputs import AgentRequest
from codes.agent.runner import run_sample
from tests.test_agent_runner import FINISH, Backend, Clock, call

ROOT = Path(__file__).resolve().parents[1]
NOW = "2026-11-14T09:00:00+07:00"

SUBS = [{"id": "sub_955", "name": "Xemflix gói Tiêu chuẩn", "price": 220000, "next_billing": "2026-11-17", "status": "paused"},
        {"id": "sub_914", "name": "TalkAI Plus", "price": 500000, "next_billing": "2026-11-10", "status": "active"},
        {"id": "sub_435", "name": "ViTube Premium", "price": 79000, "next_billing": "2026-11-14", "status": "active"},
        {"id": "sub_821", "name": "Melodify Premium", "price": 59000, "next_billing": "2026-10-31", "status": "active"}]
BOOKINGS = [{"id": "bk_58", "status": "confirmed", "flight": {"origin": "HAN", "destination": "SGN", "date": "2026-11-27"}},
            {"id": "bk_617", "status": "confirmed", "flight": {"origin": "HAN", "destination": "DAD", "date": "2026-11-23"}},
            {"id": "bk_244", "status": "confirmed", "flight": {"origin": "HAN", "destination": "DAD", "date": "2026-11-15"}}]
BILLS = [{"id": "bill_01", "type": "internet", "provider": "Vitech", "amount": 215000, "due_date": "2026-12-04"},
         {"id": "bill_02", "type": "electricity", "provider": "EVN", "amount": 848000, "due_date": "2026-12-02"},
         {"id": "bill_03", "type": "water", "provider": "Sawaco", "amount": 215000, "due_date": "2026-11-29"}]

TOOLS = ({"name": "subscriptions.list", "kind": "read", "returns": "subscriptions[]",
          "parameters": {"type": "object", "properties": {}, "required": []}},
         {"name": "subscriptions.cancel", "kind": "write",
          "parameters": {"type": "object", "required": ["subscription_id"], "properties": {
              "subscription_id": {"type": "string", "x-ref": "subscriptions.subscriptions"}}}})
CUES = IdCues({"version": 1, "tools": {"subscriptions.cancel": {"hint": True, "check": True}}, "lexicon": []})
POLICY = IdLookupPolicy({"version": 1, "tools": {"subscriptions.cancel": {"lookup": "subscriptions.list"}}})


def request(text, history=()):
    return AgentRequest(text, {"current_time": NOW}, tuple(history), TOOLS)


def best(rows, text, **kw):
    found = matches(text, rows, NOW, **kw)
    return [rows[i]["id"] for i, _, _ in found]


class RankerTests(unittest.TestCase):
    def test_fold_removes_accents_and_punctuation(self):
        self.assertEqual(fold("Đọc Sách, Pro!"), "doc sach pro")

    def test_spoken_amount_matches_the_numeric_field(self):
        self.assertEqual(best(SUBS, "Ủa gói gì mà tháng nào cũng ăn năm trăm nghìn vậy, hủy lẹ cái đó cho anh."), ["sub_914"])
        self.assertEqual(best(SUBS, "hủy gói 79k đi"), ["sub_435"])

    def test_name_overlap_ignores_words_shared_by_all_rows(self):
        self.assertEqual(best(SUBS, "Huỷ giúp tôi gói TalkAI nhé"), ["sub_914"])
        self.assertEqual(best(SUBS, "hủy gói Premium"), [])             # two rows share the word: no clear match

    def test_superlatives(self):
        self.assertEqual(best(SUBS, "hủy cái đắt hơn trong mấy gói"), ["sub_914"])
        self.assertEqual(best(SUBS, "hủy gói rẻ nhất"), ["sub_821"])

    def test_nearest_date_prefers_upcoming_rows(self):
        self.assertEqual(best(BOOKINGS, "check-in chuyến Đà Nẵng gần nhất"), ["bk_244"])

    def test_relative_day_word_matches_row_date(self):
        self.assertEqual(best(BOOKINGS, "check-in chuyến sáng mai giúp anh"), ["bk_244"])

    def test_nothing_clear_or_everything_clear_gives_no_hint(self):
        self.assertEqual(best(SUBS, "hủy giúp tôi một gói"), [])
        self.assertEqual(best(SUBS[:1], "hủy gói Xemflix"), [])          # one row: nothing to choose between

    def test_category_lexicon_points_at_the_matching_value(self):
        lexicon = {("bill_payment", "type", "electricity"): ("tien dien",)}
        self.assertEqual(best(BILLS, "thanh toán tiền điện giúp tôi", lexicon=lexicon, app="bill_payment"), ["bill_02"])
        self.assertEqual(best(BILLS, "thanh toán tiền điện giúp tôi"), [])

    def test_scores_report_the_cues(self):
        scores, cues = score_rows("hủy gói 79k", SUBS, NOW)
        self.assertEqual(cues[2], ["amount"])
        self.assertEqual(scores[0], 0.0)


class ConfigTests(unittest.TestCase):
    def test_shipped_files_load(self):
        cues = IdCues.load(ROOT / "configs/id_selection_v1.json")
        self.assertTrue(cues.hint_tools >= cues.tools)
        policy = IdLookupPolicy.load(ROOT / "configs/id_lookup_policy_v1.json")
        for tool, lookups in policy.lookup.items():
            self.assertTrue(all(l.split(".")[0] == tool.split(".")[0] for l in lookups), tool)

    def test_bad_documents_are_rejected(self):
        for bad in ({"version": 2, "tools": {}}, {"version": 1}, {"version": 1, "tools": {"a.b": {"lookup": "c.d"}}},
                    {"version": 1, "tools": {"a.b": {}}}):
            with self.assertRaises(ValueError):
                IdLookupPolicy(bad)
        with self.assertRaises(ValueError):
            IdCues({"version": 1, "tools": {}, "lexicon": [{"app": "a"}]})

    def test_hint_and_check_need_cues(self):
        with self.assertRaises(ValueError):
            IdSelector(request("x"), candidates=True)
        with self.assertRaises(ValueError):
            IdSelector(request("x"), consistency="audit")
        with self.assertRaises(ValueError):
            IdSelector(request("x"), cues=CUES, consistency="loud")


class SelectorTests(unittest.TestCase):
    TEXT = "hủy lẹ gói năm trăm nghìn cho anh"

    def selector(self, **kw):
        return IdSelector(request(self.TEXT), **{"cues": CUES, **kw})

    def test_hint_names_the_matching_row_after_a_read(self):
        selector = self.selector(candidates=True)
        hint = selector.hint("subscriptions.list", {"ok": True, "subscriptions": copy.deepcopy(SUBS)})
        self.assertIn("sub_914", hint)
        self.assertTrue(hint.startswith("CONTROLLER_HINT"))
        self.assertIsNone(selector.hint("subscriptions.cancel", {"ok": True, "subscriptions": SUBS}))   # writes get none
        self.assertIsNone(self.selector().hint("subscriptions.list", {"ok": True, "subscriptions": SUBS}))   # flag off

    def test_hint_is_limited_to_gated_apps(self):
        other = IdCues({"version": 1, "tools": {"bill_payment.pay": {"hint": True, "check": True}}, "lexicon": []})
        selector = self.selector(candidates=True, cues=other)
        self.assertIsNone(selector.hint("subscriptions.list", {"ok": True, "subscriptions": SUBS}))

    def test_lookup_is_requested_once_and_only_without_a_run_read(self):
        selector = self.selector(lookup_policy=POLICY)
        self.assertEqual(selector.needs_lookup("subscriptions.cancel"), ["subscriptions.list"])
        self.assertIsNone(selector.needs_lookup("subscriptions.cancel"))             # only once per tool
        self.assertIsNone(selector.needs_lookup("subscriptions.list"))               # not in the policy
        done = self.selector(lookup_policy=POLICY)
        done.observe("subscriptions.list", {}, {"ok": True, "subscriptions": SUBS})
        self.assertIsNone(done.needs_lookup("subscriptions.cancel"))

    def test_history_reads_do_not_count_as_a_lookup(self):
        history = ({"role": "assistant", "text": "đây", "tool_calls": [{"name": "subscriptions.list", "arguments": {}}],
                    "tool_results": [{"ok": True, "subscriptions": SUBS}]},)
        selector = IdSelector(request(self.TEXT, history), lookup_policy=POLICY)
        self.assertEqual(selector.needs_lookup("subscriptions.cancel"), ["subscriptions.list"])

    def test_check_objects_to_a_row_that_matches_worse(self):
        selector = self.selector(consistency="feedback")
        selector.observe("subscriptions.list", {}, {"ok": True, "subscriptions": copy.deepcopy(SUBS)})
        finding = selector.check("subscriptions.cancel", {"subscription_id": "sub_821"})
        self.assertEqual(finding["error"], "id_not_matching_request")
        self.assertIn("sub_914", finding["better_match"])
        self.assertIsNone(selector.check("subscriptions.cancel", {"subscription_id": "sub_821"}))   # once per path

    def test_check_accepts_the_matching_row_and_unseen_ids(self):
        selector = self.selector(consistency="feedback")
        selector.observe("subscriptions.list", {}, {"ok": True, "subscriptions": copy.deepcopy(SUBS)})
        self.assertIsNone(selector.check("subscriptions.cancel", {"subscription_id": "sub_914"}))
        self.assertIsNone(selector.check("subscriptions.cancel", {"subscription_id": "sub_999"}))

    def test_check_is_limited_to_gated_tools_and_off_mode(self):
        selector = self.selector(consistency="audit")
        selector.observe("subscriptions.list", {}, {"ok": True, "subscriptions": copy.deepcopy(SUBS)})
        self.assertIsNone(selector.check("subscriptions.list", {}))
        off = self.selector()
        off.observe("subscriptions.list", {}, {"ok": True, "subscriptions": copy.deepcopy(SUBS)})
        self.assertIsNone(off.check("subscriptions.cancel", {"subscription_id": "sub_821"}))

    def test_rows_in_history_are_checked_too(self):
        history = ({"role": "assistant", "text": "đây", "tool_calls": [{"name": "subscriptions.list", "arguments": {}}],
                    "tool_results": [{"ok": True, "subscriptions": copy.deepcopy(SUBS)}]},)
        selector = IdSelector(request(self.TEXT, history), cues=CUES, consistency="audit")
        self.assertEqual(selector.check("subscriptions.cancel", {"subscription_id": "sub_821"})["source"], "history")


class SubEnv:
    def __init__(self):
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": True}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments)})
        if name == "subscriptions.list":
            return {"ok": True, "subscriptions": copy.deepcopy(SUBS)}
        return {"ok": True, "done": True}

    def get_tool_calls(self):
        return copy.deepcopy(self.calls)

    def get_state_hash(self):
        return "0" * 64


class RunnerTests(unittest.TestCase):
    TEXT = "Ủa gói gì mà tháng nào cũng ăn năm trăm nghìn vậy, hủy lẹ cái đó cho anh."

    def run_agent(self, outputs, **options):
        self.env, self.backend = SubEnv(), Backend(outputs)
        return run_sample("s", request(self.TEXT), env_factory=lambda: self.env, backend=self.backend, release=False,
                          clock=Clock(), **options)

    def events(self, result, name):
        return [e for e in result.trace if e["event"] == name]

    def test_no_flags_means_no_new_behaviour(self):
        result = self.run_agent([call("subscriptions.list"), call("subscriptions.cancel", subscription_id="sub_821"), FINISH])
        self.assertEqual([c["arguments"] for c in self.env.calls][1], {"subscription_id": "sub_821"})
        self.assertFalse([e for e in result.trace if e["event"].startswith("id_")])
        self.assertFalse(any("CONTROLLER_HINT" in m["content"] for m in self.backend.messages[-1]))

    def test_hint_is_added_to_the_tool_message(self):
        result = self.run_agent([call("subscriptions.list"), FINISH], id_cues=CUES, id_candidates=True)
        self.assertEqual(len(self.events(result, "id_hint")), 1)
        tool_messages = [m for m in self.backend.messages[1] if m["role"] == "tool"]
        self.assertIn("sub_914", tool_messages[0]["content"].split("CONTROLLER_HINT")[1])

    def test_lookup_feedback_replaces_a_blind_write(self):
        result = self.run_agent([call("subscriptions.cancel", subscription_id="sub_120"), call("subscriptions.list"),
                                 call("subscriptions.cancel", subscription_id="sub_914"), FINISH], id_lookup_policy=POLICY)
        self.assertEqual([c["name"] for c in self.env.calls], ["subscriptions.list", "subscriptions.cancel"])
        self.assertEqual(self.events(result, "id_lookup")[0]["lookup_tools"], ["subscriptions.list"])
        self.assertIn("lookup_required", self.backend.messages[1][-1]["content"])

    def test_consistency_feedback_lets_the_model_choose_again(self):
        result = self.run_agent([call("subscriptions.list"), call("subscriptions.cancel", subscription_id="sub_821"),
                                 call("subscriptions.cancel", subscription_id="sub_914"), FINISH],
                                id_cues=CUES, id_consistency="feedback")
        self.assertEqual([c["arguments"] for c in self.env.calls[1:]], [{"subscription_id": "sub_914"}])
        self.assertEqual(self.events(result, "id_consistency")[0]["mode"], "feedback")

    def test_consistency_audit_only_logs(self):
        result = self.run_agent([call("subscriptions.list"), call("subscriptions.cancel", subscription_id="sub_821"), FINISH],
                                id_cues=CUES, id_consistency="audit")
        self.assertEqual([c["arguments"] for c in self.env.calls[1:]], [{"subscription_id": "sub_821"}])
        self.assertEqual(self.events(result, "id_consistency")[0]["mode"], "audit")


@unittest.skipUnless((ROOT / "data/train/train.jsonl").exists(), "organizer data not present")
class PoolTests(unittest.TestCase):
    def test_gated_tools_hold_up_on_the_pool(self):
        from codes.evaluation.id_selection_eval import evaluate
        catalog = json.loads((ROOT / "data/train/train_tools_catalog.json").read_text(encoding="utf-8"))
        tools = {t["name"]: t for a in catalog["apps"] for t in a["tools"]}
        pool = set(json.loads((ROOT / "splits/train_ids.json").read_text(encoding="utf-8"))["ids"])
        records = [json.loads(l) for l in (ROOT / "data/train/train.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        cues = IdCues.load(ROOT / "configs/id_selection_v1.json")
        stats, _ = evaluate(records, pool, tools)
        total = {k: sum(stats[t][k] for t in cues.tools) for k in ("cases", "hinted", "hint_right", "false_alarm")}
        self.assertGreater(total["hinted"], 100)
        self.assertGreaterEqual(total["hint_right"] / total["hinted"], 0.9)
        self.assertLessEqual(total["false_alarm"] / total["cases"], 0.05)


if __name__ == "__main__":
    unittest.main()
