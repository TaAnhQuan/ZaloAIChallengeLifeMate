"""Patched-transcript ablation: categories, patching, and the experimental benchmark mode's guards."""
import json
import tempfile
import unittest
from pathlib import Path

from codes.agent.benchmark import main as benchmark_main
from codes.agent.infer import main as infer_main
from codes.agent.patched_text import load_patched
from training_code.asr_round2.gold_patch import (VARIANTS, error_shares, gold_categories, patch_text, request_text)

GOLD = "Gọi Sếp Dũng lúc 9 giờ kém 15"
CALLS = [{"name": "contacts.search", "arguments": {"query": "Sếp Dũng"}}]
HYP = "gọi sếp dung lúc chín giờ mười lăm"


class CategoryTests(unittest.TestCase):
    def test_gold_tokens_fall_in_p1_p2_p3(self):
        tokens, cats = gold_categories(GOLD, CALLS)
        self.assertEqual(tokens, ["gọi", "sếp", "dũng", "lúc", "chín", "giờ", "kém", "mười", "năm"])
        self.assertEqual(cats, ["P3", "P2", "P2", "P3", "P1", "P1", "P1", "P1", "P1"])

    def test_numbers_inside_a_slot_belong_to_p1(self):
        calls = [{"name": "reminders.create", "arguments": {"content": "mua 2 chai sữa"}}]
        _, cats = gold_categories("nhắc mua 2 chai sữa nhé", calls)
        self.assertEqual(cats, ["P3", "P2", "P1", "P2", "P2", "P3"])

    def test_no_slots_means_only_p1_and_p3(self):
        _, cats = gold_categories("chào bạn lúc 8 giờ", [])
        self.assertEqual(set(cats), {"P1", "P3"})


class PatchTests(unittest.TestCase):
    def patch(self, name, hyp=HYP):
        return patch_text(GOLD, CALLS, hyp, VARIANTS[name])

    def test_p0_only_changes_the_style(self):
        self.assertEqual(self.patch("P0"), "gọi sếp dung lúc chín giờ mười năm")

    def test_p1_restores_the_missing_kem(self):
        self.assertEqual(self.patch("P1"), "gọi sếp dung lúc chín giờ kém mười năm")

    def test_p2_fixes_the_name_only(self):
        self.assertEqual(self.patch("P2"), "gọi sếp dũng lúc chín giờ mười năm")

    def test_p1p2_fixes_both_and_all_equals_the_canonical_gold(self):
        self.assertEqual(self.patch("P1P2"), "gọi sếp dũng lúc chín giờ kém mười năm")
        self.assertEqual(self.patch("ALL"), "gọi sếp dũng lúc chín giờ kém mười năm")

    def test_p3_fixes_other_words_and_drops_inserted_ones(self):
        hyp = "ờ gọi sếp dung lúc chín giờ mười lăm"
        self.assertEqual(self.patch("P3", hyp), "gọi sếp dung lúc chín giờ mười năm")        # inserted "ờ" removed
        self.assertEqual(self.patch("P1", hyp), "ờ gọi sếp dung lúc chín giờ kém mười năm")  # P1 keeps insertions
        self.assertEqual(self.patch("ALL", hyp), self.patch("ALL"))

    def test_a_wrong_non_critical_word_is_p3(self):
        hyp = "gọi sếp dũng nhớ chín giờ kém mười lăm"
        self.assertEqual(self.patch("P1P2", hyp), "gọi sếp dũng nhớ chín giờ kém mười năm")
        self.assertEqual(self.patch("P3", hyp), "gọi sếp dũng lúc chín giờ kém mười năm")

    def test_perfect_hypothesis_is_unchanged_by_every_variant(self):
        for name in VARIANTS:
            self.assertEqual(self.patch(name, GOLD), "gọi sếp dũng lúc chín giờ kém mười năm")

    def test_nothing_about_the_gold_leaks_through_p0(self):
        self.assertNotIn("kém", self.patch("P0"))
        self.assertNotIn("dũng", self.patch("P0"))


class StatsAndFileTests(unittest.TestCase):
    def test_error_shares_count_wrong_tokens_per_category(self):
        records = {"a": {"audio_text": GOLD, "label": {"tool_calls": CALLS}}}
        rows = [{"id": "a", "clips": [{"turn_index": None, "text": HYP}]}]
        stats = error_shares(records, rows)
        self.assertEqual(stats["P1"], {"gold_tokens": 5, "wrong": 1})     # kém missing
        self.assertEqual(stats["P2"], {"gold_tokens": 2, "wrong": 1})     # dũng -> dung
        self.assertEqual(stats["P3"], {"gold_tokens": 2, "wrong": 0})
        self.assertEqual(stats["inserted"], 0)

    def test_request_text_picks_the_request_clip(self):
        row = {"id": "a", "clips": [{"turn_index": 0, "text": "old"}, {"turn_index": None, "text": "now"}]}
        self.assertEqual(request_text(row), "now")

    def test_load_patched_validates_rows(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "good.jsonl"
            good.write_text(json.dumps({"id": "a", "kind": "request", "turn_index": None, "text": "xin chào"}) + "\n")
            self.assertEqual(load_patched(good), {"a": "xin chào"})
            for bad in ({"id": "a", "kind": "history", "turn_index": 0, "text": "x"},
                        {"id": "a", "kind": "request", "turn_index": None, "text": " "},
                        {"id": "a", "kind": "request", "turn_index": None, "text": "x", "ref": "gold"}):
                path = Path(d) / "bad.jsonl"
                path.write_text(json.dumps(bad) + "\n")
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load_patched(path)
            dup = Path(d) / "dup.jsonl"
            row = json.dumps({"id": "a", "kind": "request", "turn_index": None, "text": "x"}) + "\n"
            dup.write_text(row + row)
            with self.assertRaises(ValueError):
                load_patched(dup)


class ExperimentalModeGuardTests(unittest.TestCase):
    def test_benchmark_refuses_patched_mode_without_the_experimental_flag_or_inputs(self):
        base = ["--model", "qwen3.5", "--text-mode", "patched", "--output-dir", "unused"]
        for extra in ([], ["--recognition-run", "x"], ["--patched-transcripts", "p.jsonl"],
                      ["--recognition-run", "x", "--patched-transcripts", "p.jsonl"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                benchmark_main(base + extra)

    def test_benchmark_refuses_patched_files_in_other_modes(self):
        with self.assertRaises(SystemExit):
            benchmark_main(["--model", "qwen3.5", "--text-mode", "gold", "--patched-transcripts", "p.jsonl",
                            "--output-dir", "unused"])

    def test_the_submission_runner_has_no_text_mode_at_all(self):
        with self.assertRaises(SystemExit):
            infer_main(["--split", "public_test", "--output-dir", "unused", "--asr-python", __file__,
                        "--text-mode", "patched"])


if __name__ == "__main__":
    unittest.main()
