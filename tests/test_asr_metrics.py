"""Unit tests for codes/asr_tools/asr_metrics.py (number normalization, canonical form, critical-slot metrics)."""
import unicodedata
import unittest

from codes.asr_tools import asr_metrics as am


class IntToSpokenTests(unittest.TestCase):
    def test_small_numbers(self):
        self.assertEqual(am.int_to_spoken(0), "không")
        self.assertEqual(am.int_to_spoken(4), "bốn")
        self.assertEqual(am.int_to_spoken(5), "năm")
        self.assertEqual(am.int_to_spoken(9), "chín")

    def test_teens(self):
        self.assertEqual(am.int_to_spoken(10), "mười")
        self.assertEqual(am.int_to_spoken(11), "mười một")
        self.assertEqual(am.int_to_spoken(14), "mười bốn")
        self.assertEqual(am.int_to_spoken(15), "mười lăm")

    def test_tens_with_special_units(self):
        self.assertEqual(am.int_to_spoken(20), "hai mươi")
        self.assertEqual(am.int_to_spoken(21), "hai mươi mốt")
        self.assertEqual(am.int_to_spoken(24), "hai mươi tư")
        self.assertEqual(am.int_to_spoken(25), "hai mươi lăm")
        self.assertEqual(am.int_to_spoken(42), "bốn mươi hai")
        self.assertEqual(am.int_to_spoken(90), "chín mươi")

    def test_hundreds(self):
        self.assertEqual(am.int_to_spoken(100), "một trăm")
        self.assertEqual(am.int_to_spoken(105), "một trăm linh năm")
        self.assertEqual(am.int_to_spoken(110), "một trăm mười")
        self.assertEqual(am.int_to_spoken(115), "một trăm mười lăm")
        self.assertEqual(am.int_to_spoken(999), "chín trăm chín mươi chín")

    def test_thousands_and_above(self):
        self.assertEqual(am.int_to_spoken(1000), "một nghìn")
        self.assertEqual(am.int_to_spoken(1005), "một nghìn không trăm linh năm")
        self.assertEqual(am.int_to_spoken(2026), "hai nghìn không trăm hai mươi sáu")
        self.assertEqual(am.int_to_spoken(500_000), "năm trăm nghìn")
        self.assertEqual(am.int_to_spoken(1_000_000), "một triệu")
        self.assertEqual(am.int_to_spoken(1_500_000), "một triệu năm trăm nghìn")

    def test_rejects_unsupported_values(self):
        for bad in (-1, True, 10**12, 1.5, "3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                am.int_to_spoken(bad)

    def test_amount_with_a_half(self):
        self.assertEqual(am.amount_spoken(1_500_000), "một triệu rưỡi")
        self.assertEqual(am.amount_spoken(2_500), "hai nghìn rưỡi")
        self.assertEqual(am.amount_spoken(500_000), "năm trăm nghìn")
        self.assertEqual(am.amount_spoken(2_000_000), "hai triệu")


class ParseCardinalTests(unittest.TestCase):
    def test_accepts_variants(self):
        self.assertEqual(am.parse_cardinal("hai mươi mốt".split()), 21)
        self.assertEqual(am.parse_cardinal("hai mươi tư".split()), 24)
        self.assertEqual(am.parse_cardinal("mười lăm".split()), 15)
        self.assertEqual(am.parse_cardinal("một trăm lẻ năm".split()), 105)
        self.assertEqual(am.parse_cardinal("năm ngàn".split()), 5000)

    def test_refuses_colloquial_or_malformed(self):
        for words in ("một trăm năm", "một nghìn hai", "hai hai", "một mười", "", "linh năm", "mươi"):
            with self.subTest(words=words):
                self.assertIsNone(am.parse_cardinal(words.split()))

    def test_round_trip_zero_to_9999(self):
        for n in range(10_000):
            self.assertEqual(am.parse_cardinal(am.int_to_spoken(n).split()), n, n)

    def test_round_trip_large(self):
        for n in (1_234_567, 987_654_321, 5_000_000_005, 40_000_000_000, 100_100_100):
            self.assertEqual(am.parse_cardinal(am.int_to_spoken(n).split()), n, n)


class SpokenToDigitsTests(unittest.TestCase):
    def test_time(self):
        self.assertEqual(am.spoken_to_digits("tám giờ mười lăm"), "8 giờ 15")

    def test_number_run(self):
        self.assertEqual(am.spoken_to_digits("bốn mươi hai phố huế"), "42 phố huế")
        self.assertEqual(am.spoken_to_digits("hai mươi mốt"), "21")

    def test_text_without_numbers_is_untouched(self):
        self.assertEqual(am.spoken_to_digits("gọi cho anh long"), "gọi cho anh long")

    def test_known_ambiguity_is_documented_behaviour(self):
        self.assertEqual(am.spoken_to_digits("năm nay"), "5 nay")

    def test_digits_round_trip(self):
        for n in range(1, 100):
            self.assertEqual(am.spoken_to_digits(am.int_to_spoken(n)), str(n), n)


class SpokenFormTests(unittest.TestCase):
    def check(self, text, expected, flagged=()):
        out, flags = am.spoken_form(text)
        self.assertEqual(out, expected)
        self.assertEqual(flags, list(flagged))

    def test_time_with_kem(self):
        self.check("8 giờ kém 15", "tám giờ kém mười lăm")

    def test_street_number(self):
        self.check("42 phố Huế", "bốn mươi hai phố Huế")

    def test_temperature(self):
        self.check("26 độ", "hai mươi sáu độ")
        self.check("26°C", "hai mươi sáu độ c")

    def test_money_suffixes(self):
        self.check("500k", "năm trăm nghìn")
        self.check("500 nghìn", "năm trăm nghìn")
        self.check("1,5 triệu", "một triệu rưỡi")
        self.check("1.500.000 đồng", "một triệu năm trăm nghìn đồng")
        self.check("500.000đ", "năm trăm nghìn đồng")

    def test_already_spoken_is_untouched(self):
        self.check("một triệu rưỡi", "một triệu rưỡi")

    def test_clock_forms(self):
        self.check("8h30", "tám giờ ba mươi")
        self.check("8:05", "tám giờ linh năm")
        self.check("9:00", "chín giờ")

    def test_weekday_and_month(self):
        self.check("thứ 4", "thứ tư")
        self.check("thứ 7", "thứ bảy")
        self.check("tháng 4", "tháng tư")
        self.check("tháng 11", "tháng mười một")

    def test_date_and_year(self):
        self.check("29/11", "hai mươi chín tháng mười một")
        self.check("năm 2026", "năm hai nghìn không trăm hai mươi sáu")

    def test_percent_and_decimal(self):
        self.check("50%", "năm mươi phần trăm")
        self.check("2,5 độ", "hai phẩy năm độ")
        self.check("0,25", "không phẩy hai mươi lăm")

    def test_other_text_and_case_preserved(self):
        self.check("Gọi Sếp Dũng lúc 9 giờ.", "Gọi Sếp Dũng lúc chín giờ.")

    def test_ambiguous_tokens_are_listed_not_guessed(self):
        self.check("Cơm tấm Sài Gòn 168", "Cơm tấm Sài Gòn 168", ["168"])
        self.check("Góc Phố 24h", "Góc Phố 24h", ["24h"])
        self.check("gọi 0912345678", "gọi 0912345678", ["0912345678"])
        self.check("tuyến 08", "tuyến 08", ["08"])

    def test_letters_plus_digits_are_not_numbers(self):
        for text in ("VTV1", "ron95", "e5", "500kg"):
            with self.subTest(text=text):
                self.check(text, text)

    def test_three_digits_before_a_unit_are_a_quantity(self):
        self.check("dưới 123 triệu", "dưới một trăm hai mươi ba triệu")


class CanonicalTests(unittest.TestCase):
    def test_digits_and_words_agree(self):
        self.assertEqual(am.canonical_text("8 giờ kém 15"), am.canonical_text("tám giờ kém mười lăm"))
        self.assertEqual(am.canonical_text("1,5 triệu"), am.canonical_text("một triệu rưỡi"))
        self.assertEqual(am.canonical_text("42 phố Huế"), am.canonical_text("bốn mươi hai phố Huế"))

    def test_spelling_variants_merge(self):
        self.assertEqual(am.canonical_text("hai mươi mốt"), am.canonical_text("hai mươi một"))
        self.assertEqual(am.canonical_text("hai mươi tư"), am.canonical_text("hai mươi bốn"))
        self.assertEqual(am.canonical_text("năm ngàn"), am.canonical_text("năm nghìn"))
        self.assertEqual(am.canonical_text("một trăm lẻ năm"), am.canonical_text("một trăm linh năm"))
        self.assertEqual(am.canonical_text("thứ tư"), am.canonical_text("thứ bốn"))

    def test_tu_outside_numbers_is_kept(self):
        self.assertEqual(am.canonical_text("tư vấn"), "tư vấn")

    def test_case_punctuation_and_whitespace(self):
        self.assertEqual(am.canonical_text("  Gọi, ANH Long!  "), "gọi anh long")

    def test_nfc(self):
        decomposed = unicodedata.normalize("NFD", "Sếp Dũng")
        self.assertEqual(am.canonical_text(decomposed), am.canonical_text("Sếp Dũng"))

    def test_empty(self):
        self.assertEqual(am.canonical_text(""), "")
        self.assertEqual(am.canonical_text(None), "")

    def test_different_numbers_stay_different(self):
        self.assertNotEqual(am.canonical_text("8 giờ kém 15"), am.canonical_text("8 giờ 15"))


class AlignmentTests(unittest.TestCase):
    def test_ops(self):
        self.assertEqual([o[0] for o in am.alignment(list("abc"), list("axc"))], ["ok", "sub", "ok"])
        self.assertEqual([o[0] for o in am.alignment(list("abc"), list("ac"))].count("del"), 1)
        self.assertEqual([o[0] for o in am.alignment(list("ac"), list("abc"))].count("ins"), 1)

    def test_empty_sides(self):
        self.assertEqual(am.alignment(["a"], []), [("del", 0, None)])
        self.assertEqual(am.alignment([], ["a"]), [("ins", None, 0)])
        self.assertEqual(am.alignment([], []), [])

    def test_edit_count(self):
        self.assertEqual(am.edit_count("kitten", "sitting"), 3)
        self.assertEqual(am.edit_count([], ["a", "b"]), 2)


class ClipMetricTests(unittest.TestCase):
    def test_identical(self):
        m = am.clip_metrics("Gọi anh Long lúc 9 giờ", "gọi anh long lúc chín giờ")
        self.assertEqual((m["norm_edits"], m["cer_edits"], m["crit_wrong"]), (0, 0, 0))

    def test_raw_counts_digit_vs_word_but_normalized_does_not(self):
        m = am.clip_metrics("Hẹn 8 giờ", "hẹn tám giờ")
        self.assertEqual(m["raw_edits"], 1)
        self.assertEqual(m["norm_edits"], 0)

    def test_dropped_kem_is_a_critical_error(self):
        m = am.clip_metrics("nhắc lúc tám giờ kém mười lăm", "nhắc lúc tám giờ mười lăm")
        self.assertEqual(m["norm_edits"], 1)
        self.assertEqual((m["crit_total"], m["crit_wrong"]), (5, 1))

    def test_name_error_is_not_critical(self):
        m = am.clip_metrics("gọi anh Long", "gọi anh Lâm")
        self.assertEqual(m["norm_edits"], 1)
        self.assertEqual((m["crit_total"], m["crit_wrong"]), (0, 0))

    def test_wrong_number_is_critical(self):
        m = am.clip_metrics("hai giờ", "ba giờ")
        self.assertEqual((m["crit_total"], m["crit_wrong"]), (2, 1))

    def test_cer_grows_with_substitution(self):
        self.assertGreater(am.clip_metrics("gọi anh long", "gọi anh lâm")["cer_edits"], 0)

    def test_empty_hypothesis(self):
        m = am.clip_metrics("gọi anh long", "")
        self.assertEqual(m["norm_edits"], 3)

    def mask(self, text):
        return am.critical_mask(am.canonical_tokens(text))

    def test_number_clock_money_and_weekday_words_are_critical(self):
        self.assertEqual(self.mask("một triệu rưỡi"), [True, True, True])
        self.assertEqual(self.mask("hai trăm nghìn đồng"), [True] * 4)
        self.assertEqual(self.mask("thứ hai"), [True, True])
        self.assertEqual(self.mask("chủ nhật"), [True, True])
        self.assertEqual(self.mask("năm giờ"), [True, True])
        self.assertEqual(self.mask("kém 15"), [True, True, True])
        self.assertEqual(self.mask("VTV1"), [True])

    def test_words_with_another_meaning_are_critical_only_in_a_number_context(self):
        for text in ("có không", "bây giờ", "đồng nghiệp", "bác Ba", "năm nay", "thứ gì", "chủ nhà", "kém hơn", "gọi anh"):
            with self.subTest(text=text):
                self.assertEqual(self.mask(text), [False] * len(am.canonical_tokens(text)))
        self.assertEqual(self.mask("không giờ"), [True, True])

    def test_southern_negation_is_a_word_error_but_not_a_critical_error(self):
        m = am.clip_metrics("có hông", "có không")
        self.assertEqual(m["norm_edits"], 1)
        self.assertEqual((m["crit_total"], m["crit_wrong"]), (0, 0))
        m = am.clip_metrics("nhắc lúc không giờ", "nhắc lúc hông giờ")
        self.assertEqual((m["crit_total"], m["crit_wrong"]), (2, 1))

    def test_is_critical_single_token_check(self):
        for tok in ("rưỡi", "kém", "giờ", "phút", "thứ", "nhật", "đồng", "nghìn", "triệu", "tỷ", "vtv1"):
            self.assertTrue(am.is_critical(tok), tok)
        self.assertFalse(am.is_critical("anh"))


class SlotTests(unittest.TestCase):
    CALLS = [{"name": "contacts.search", "arguments": {"query": "Sếp Dũng"}},
             {"name": "calendar.update_event",
              "arguments": {"event_id": "evt_01", "start": "2026-11-29T09:00:00+07:00"}}]

    def test_literal_slots_keep_names_only(self):
        slots = am.literal_slots("Nhắn Sếp Dũng giờ mới", self.CALLS)
        self.assertEqual([s["tokens"] for s in slots], [["sếp", "dũng"]])

    def test_paraphrased_argument_is_not_a_slot(self):
        calls = [{"name": "sms.send", "arguments": {"content": "dời chạy bộ"}}]
        self.assertEqual(am.literal_slots("hoãn buổi chạy lại nhé", calls), [])

    def test_numeric_spans(self):
        spans = am.numeric_spans(am.canonical_tokens("nhắc lúc 8 giờ kém 15 tối nay"))
        self.assertEqual(spans, [["tám", "giờ", "kém", "mười", "năm"]])
        self.assertEqual(am.numeric_spans(["thứ", "hai"]), [["thứ", "hai"]])
        self.assertEqual(am.numeric_spans(["chủ", "nhật"]), [["chủ", "nhật"]])
        self.assertEqual(am.numeric_spans(["bây", "giờ"]), [])
        self.assertEqual(am.numeric_spans(am.canonical_tokens("bây giờ là tám giờ")), [["tám", "giờ"]])
        for text in ("đồng nghiệp", "có không", "năm nay", "bác Ba"):
            self.assertEqual(am.numeric_spans(am.canonical_tokens(text)), [], text)

    def test_recovery_exact(self):
        r = am.slot_recovery("Gọi Sếp Dũng lúc 9 giờ kém 15", self.CALLS[:1], "gọi sếp dũng lúc chín giờ kém mười lăm")
        self.assertEqual((r["literal_total"], r["literal_exact"], r["span_total"], r["span_ok"]), (1, 1, 1, 1))

    def test_recovery_loses_the_span_when_kem_is_dropped(self):
        r = am.slot_recovery("Gọi Sếp Dũng lúc 9 giờ kém 15", self.CALLS[:1], "gọi sếp dũng lúc chín giờ mười lăm")
        self.assertEqual((r["literal_exact"], r["span_ok"]), (1, 0))

    def test_recovery_fuzzy_name(self):
        calls = [{"name": "contacts.search", "arguments": {"query": "Anh Long Hải"}}]
        r = am.slot_recovery("gọi Anh Long Hải giúp tôi", calls, "gọi anh long hài giúp tôi")
        self.assertEqual((r["literal_exact"], r["literal_fuzzy"]), (0, 1))

    def test_recovery_uses_any_nbest_candidate(self):
        calls = [{"name": "contacts.search", "arguments": {"query": "Sếp Dũng"}}]
        r = am.slot_recovery("gọi Sếp Dũng", calls, ["gọi sếp dung", "gọi sếp dũng"])
        self.assertEqual(r["literal_exact"], 1)

    def test_no_slots(self):
        r = am.slot_recovery("chào bạn", [], "chào bạn")
        self.assertEqual((r["literal_total"], r["span_total"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
