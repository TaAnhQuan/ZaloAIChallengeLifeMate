"""Calendar-date hints for relative day words."""
import unittest

from codes.agent.date_hints import date_hints, date_readings
from codes.agent.inputs import AgentRequest
from codes.agent.prompts import build_messages

THURSDAY = "2026-10-01T09:00:00+07:00"  # Thursday


def dates(text, now=THURSDAY):
    return [(m, d.isoformat()) for m, d in date_readings(text, now)]


class ReadingTests(unittest.TestCase):
    def test_tomorrow_with_time_of_day_and_bare(self):
        self.assertEqual(dates("9 giờ sáng mai nhắc tôi"), [("sáng mai", "2026-10-02")])
        self.assertEqual(dates("nếu mai mưa thì hủy"), [("mai", "2026-10-02")])
        self.assertEqual(dates("Mai nếu mưa thì hủy"), [("Mai", "2026-10-02")])

    def test_the_name_mai_is_not_tomorrow(self):
        self.assertEqual(dates("chuyển tiền cho cô Mai nhé"), [])
        self.assertEqual(dates("nhắn cho Mai là tớ tới rồi"), [])
        self.assertEqual(dates("gọi cho mai giúp tôi"), [])

    def test_weekday_conventions(self):
        self.assertEqual(dates("thứ bảy này"), [("thứ bảy này", "2026-10-03")])
        self.assertEqual(dates("thứ ba tuần sau"), [("thứ ba tuần sau", "2026-10-06")])
        self.assertEqual(dates("thứ hai"), [("thứ hai", "2026-10-05")])
        self.assertEqual(dates("Chủ nhật tới"), [("Chủ nhật tới", "2026-10-11")])
        self.assertEqual(dates("thứ 6"), [("thứ 6", "2026-10-02")])
        self.assertEqual(dates("thứ năm"), [("thứ năm", "2026-10-08")])  # bare weekday: never today

    def test_ordinals_and_bad_times_are_ignored(self):
        self.assertEqual(dates("cái thứ hai trong danh sách"), [])
        self.assertEqual(dates("sáng mai", "not a time"), [])
        self.assertEqual(date_hints("không có ngày nào", THURSDAY), "")


class PromptTests(unittest.TestCase):
    def test_hint_follows_the_request_only_when_enabled(self):
        request = AgentRequest("Đặt báo thức 7 giờ sáng mai", {"current_time": THURSDAY}, (), ())
        plain = build_messages(request)[-1]["content"]
        hinted = build_messages(request, date_hints=True)[-1]["content"]
        self.assertNotIn("DATE_READINGS", plain)
        self.assertTrue(hinted.startswith(plain))
        self.assertIn('"sáng mai" => 2026-10-02 (Thứ sáu)', hinted)


if __name__ == "__main__":
    unittest.main()
