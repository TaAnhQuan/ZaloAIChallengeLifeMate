"""codes/vi_text/numbers_vi.py: spoken numbers, digit-by-digit readings, elisions, money, times, weekdays."""
import unittest

from codes.asr_tools.asr_metrics import int_to_spoken
from codes.vi_text import numbers_vi as nv


def best(text, **kw):
    mentions = nv.parse_numbers(text)
    assert mentions, f"no mention in {text!r}"
    return nv.pick(mentions[0].candidates, **kw)


def values(text):
    return {(c.kind, c.value) for m in nv.parse_numbers(text) for c in m.candidates}


class CardinalTests(unittest.TestCase):
    def test_round_trip_with_the_spoken_form_of_every_number_below_10000(self):
        for n in range(10_000):
            self.assertEqual(nv.cardinal(int_to_spoken(n).split()), n, n)

    def test_own_spoken_helper_is_a_valid_cardinal(self):
        for n in list(range(0, 120)) + [500, 1005, 1500, 2026, 9999]:
            self.assertEqual(nv.cardinal(nv._spoken(n)), n, n)

    def test_variants_are_accepted(self):
        self.assertEqual(nv.cardinal("hai mươi mốt".split()), 21)
        self.assertEqual(nv.cardinal("hai mươi tư".split()), 24)
        self.assertEqual(nv.cardinal("một trăm lẻ năm".split()), 105)
        self.assertEqual(nv.cardinal("năm ngàn".split()), 5000)

    def test_colloquial_or_malformed_are_not_cardinals(self):
        for words in ("một trăm năm", "một nghìn hai", "hai hai", "một mười", "linh năm", "hai sáu"):
            self.assertIsNone(nv.cardinal(words.split()), words)

    def test_tokens_keep_numbers_with_separators(self):
        self.assertEqual(nv.tokens("Nhắn 1,5 triệu lúc 8:30 nhé!"), ["nhắn", "1,5", "triệu", "lúc", "8:30", "nhé"])


class DigitReadingTests(unittest.TestCase):
    def test_digit_token(self):
        self.assertEqual(best("để 26 độ").value, 26)
        self.assertEqual(best("để 26 độ").kind, "digits")

    def test_cardinal_reading(self):
        c = best("hai mươi sáu độ")
        self.assertEqual((c.value, c.kind), (26, "cardinal"))

    def test_digit_by_digit_readings(self):
        for text, expected in (("hai sáu độ", 26), ("chín lăm", 95), ("bốn hai phố", 42), ("một hai ba", 123)):
            with self.subTest(text=text):
                c = best(text)
                self.assertEqual((c.value, c.kind), (expected, "digitwise"))

    def test_leading_zero_digitwise_stays_a_string(self):
        self.assertEqual(best("không chín một hai").value, "0912")

    def test_long_digit_strings_are_phone_like(self):
        c = best("0912345678")
        self.assertEqual(c.value, "0912345678")

    def test_decimal_and_dotted_thousands(self):
        self.assertEqual(best("2,5 độ").value, 2.5)
        self.assertEqual(best("1.500.000 đồng").value, 1_500_000)


class ElisionTests(unittest.TestCase):
    def test_one_hundred_seventy_one(self):
        self.assertIn(("elided", 171), values("một trăm bảy mốt"))

    def test_two_hundred_and_five_means_two_fifty(self):
        self.assertIn(("elided", 250), values("hai trăm năm"))
        self.assertNotIn(("cardinal", 205), values("hai trăm năm"))

    def test_scale_followed_by_one_digit(self):
        self.assertIn(("elided", 2_300_000), values("hai triệu ba"))
        self.assertIn(("elided", 1200), values("một nghìn hai"))

    def test_proper_cardinal_outranks_elision(self):
        mention = nv.parse_numbers("một trăm linh năm")[0]
        self.assertEqual((mention.best.kind, mention.best.value), ("cardinal", 105))


class MoneyTests(unittest.TestCase):
    def test_half_million(self):
        self.assertEqual(best("nửa triệu").value, 500_000)

    def test_a_million_and_a_half(self):
        c = best("một triệu rưỡi")
        self.assertEqual((c.kind, c.value), ("money", 1_500_000))

    def test_two_and_a_half_thousand(self):
        self.assertEqual(best("hai nghìn rưỡi").value, 2500)

    def test_five_hundred_thousand_dong(self):
        c = best("năm trăm nghìn đồng")
        self.assertEqual((c.kind, c.value), ("money", 500_000))

    def test_suffix_forms(self):
        self.assertEqual(best("500k").value, 500_000)
        self.assertEqual(best("2tr").value, 2_000_000)
        self.assertEqual(best("1,5 triệu").value, 1_500_000)
        self.assertEqual(best("500 nghìn").value, 500_000)
        self.assertEqual(best("2 triệu rưỡi").value, 2_500_000)


class TimeTests(unittest.TestCase):
    def test_plain_hour_has_morning_and_afternoon_candidates(self):
        cands = nv.parse_numbers("tám giờ")[0].candidates
        self.assertEqual([c.value for c in cands], ["08:00", "20:00"])

    def test_cue_words_decide_the_half_of_the_day(self):
        self.assertEqual(best("ba giờ chiều").value, "15:00")
        self.assertEqual(best("tám giờ tối").value, "20:00")
        self.assertEqual(best("tám giờ sáng").value, "08:00")

    def test_minus_a_quarter(self):
        self.assertEqual(best("tám giờ kém mười lăm").value, "07:45")
        self.assertEqual(best("9 giờ kém 15").value, "08:45")

    def test_half_past_without_gio(self):
        self.assertEqual(best("bảy rưỡi").value, "07:30")

    def test_minutes_in_words_and_digit_pairs(self):
        self.assertEqual(best("tám giờ mười lăm").value, "08:15")
        self.assertEqual(best("tám giờ ba mươi phút").value, "08:30")
        self.assertEqual(best("tám giờ ba năm").value, "08:35")

    def test_digit_clock_forms(self):
        self.assertEqual(best("8:30").value, "08:30")
        self.assertEqual(best("8h30").value, "08:30")
        self.assertEqual(best("7g05").value, "07:05")

    def test_invalid_times_are_dropped(self):
        self.assertEqual([m for m in nv.parse_numbers("hai mươi lăm giờ")], [])
        self.assertEqual(nv._times(8, 75, "", "x"), [])

    def test_midnight_wraps(self):
        self.assertEqual(best("một giờ kém mười lăm").value, "00:45")


class WeekdayTests(unittest.TestCase):
    def test_weekdays(self):
        self.assertEqual(best("thứ hai").value, 1)
        self.assertEqual(best("thứ tư").value, 3)
        self.assertEqual(best("thứ bảy").value, 6)
        self.assertEqual(best("chủ nhật").value, 7)
        self.assertEqual(best("thứ 4").value, 3)


class AmbiguousWordTests(unittest.TestCase):
    def test_negation_year_and_father_have_low_confidence(self):
        for text in ("không có", "năm nay", "bác ba"):
            with self.subTest(text=text):
                m = nv.parse_numbers(text)
                self.assertTrue(m and m[0].best.confidence <= 0.2, text)

    def test_text_without_numbers_has_no_mentions(self):
        self.assertEqual(nv.parse_numbers("gọi cho anh Long nhé"), [])

    def test_two_separate_numbers_are_two_mentions(self):
        mentions = nv.parse_numbers("đặt báo thức tám giờ và bật quạt số ba")
        self.assertEqual(len(mentions), 2)


class PickTests(unittest.TestCase):
    def test_bounds_choose_between_readings(self):
        mention = nv.parse_numbers("hai sáu độ")[0]
        self.assertEqual(nv.pick(mention.candidates, lo=16, hi=30).value, 26)
        self.assertIsNone(nv.pick(mention.candidates, lo=100, hi=200))

    def test_kind_filter(self):
        mention = nv.parse_numbers("tám giờ")[0]
        self.assertIsNone(nv.pick(mention.candidates, kinds={"money"}))
        self.assertEqual(nv.pick(mention.candidates, kinds={"time"}).value, "08:00")

    def test_bounds_ignore_non_numeric_values_only_when_unbounded(self):
        mention = nv.parse_numbers("tám giờ")[0]
        self.assertEqual(nv.pick(mention.candidates).value, "08:00")
        self.assertIsNone(nv.pick(mention.candidates, lo=0))

    def test_ambiguity_flag(self):
        self.assertTrue(nv.is_ambiguous(nv.parse_numbers("tám giờ")[0].candidates, margin=0.3))
        self.assertFalse(nv.is_ambiguous(nv.parse_numbers("hai mươi sáu")[0].candidates))

    def test_empty_candidates(self):
        self.assertIsNone(nv.pick([]))
        self.assertFalse(nv.is_ambiguous([]))


if __name__ == "__main__":
    unittest.main()
