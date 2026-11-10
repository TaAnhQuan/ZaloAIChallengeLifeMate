"""Optional number-readings hint: content, silence on plain text, and that it is off by default."""
import unittest
from types import SimpleNamespace

from codes.agent.prompts import build_messages
from codes.vi_text.hints import number_hints


class HintTests(unittest.TestCase):
    def test_digit_by_digit_and_time_forms_are_listed(self):
        hint = number_hints("để hai sáu độ và nhắc tôi tám giờ kém mười lăm")
        self.assertIn('"hai sáu" => digitwise 26', hint)
        self.assertIn("07:45", hint)

    def test_money_and_weekday_forms_are_listed(self):
        hint = number_hints("chuyển một triệu rưỡi vào thứ tư")
        self.assertIn("money 1500000", hint)
        self.assertIn("weekday 3", hint)

    def test_plain_digits_and_cardinals_are_left_alone(self):
        self.assertEqual(number_hints("đặt báo thức 26 độ"), "")
        self.assertEqual(number_hints("hai mươi sáu độ"), "")

    def test_text_without_numbers_has_no_hint(self):
        self.assertEqual(number_hints("gọi cho anh Long nhé"), "")

    def test_at_most_six_mentions(self):
        text = " và ".join(["tám giờ kém mười lăm"] * 9)
        self.assertEqual(number_hints(text).count("\n- "), 6)             # header line, then at most 6 items

    def test_negation_is_not_hinted(self):
        self.assertEqual(number_hints("có không"), "")


class PromptTests(unittest.TestCase):
    REQUEST = SimpleNamespace(to_payload=lambda: {"context": {}, "tools": [], "history": [],
                                                   "request_text": "để hai sáu độ nhé"})

    def test_off_by_default_and_identical_to_the_old_prompt(self):
        off = build_messages(self.REQUEST)
        self.assertEqual(off[-1]["content"], "CURRENT_REQUEST\nđể hai sáu độ nhé")
        self.assertEqual(off, build_messages(self.REQUEST, number_hints=False))

    def test_on_appends_the_hint_after_the_request(self):
        on = build_messages(self.REQUEST, number_hints=True)
        self.assertTrue(on[-1]["content"].startswith("CURRENT_REQUEST\nđể hai sáu độ nhé\n\nNUMBER_READINGS"))
        self.assertEqual(on[:-1], build_messages(self.REQUEST)[:-1])

    def test_on_with_nothing_to_say_changes_nothing(self):
        plain = SimpleNamespace(to_payload=lambda: {"context": {}, "tools": [], "history": [], "request_text": "chào bạn"})
        self.assertEqual(build_messages(plain, number_hints=True), build_messages(plain))


if __name__ == "__main__":
    unittest.main()
