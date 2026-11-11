"""Optional prompt hint: calendar dates for relative day words (default off: ``--date-hints``).

Conventions measured on the training pool (gold argument dates, ``splits/train_ids.json``):

- "mai" (tomorrow) next to a time of day ("sáng mai", "9 giờ tối mai"): today + 1 day (102 of 104).
- "thứ X này" / "thứ X tuần này": that weekday in the current Monday-Sunday week (4 of 4).
- "thứ X tuần sau" / "tuần tới" / "thứ X tới": that weekday in the following week (8 of 9).
- A bare "thứ X" / "chủ nhật": the next such day after today (16 of 21).

"Mai" is also a common given name, so it is read as "tomorrow" only in lowercase, not after an honorific or a
word that introduces a person, or at the start of a sentence before a few words that cannot follow a name.
"Mốt" (the day after tomorrow) is not handled.
"""
from __future__ import annotations

import datetime as dt
import re

WEEKDAYS = {"hai": 0, "ba": 1, "tư": 2, "năm": 3, "sáu": 4, "bảy": 5, "2": 0, "3": 1, "4": 2, "5": 3, "6": 4, "7": 5}
NAMES = ("Thứ hai", "Thứ ba", "Thứ tư", "Thứ năm", "Thứ sáu", "Thứ bảy", "Chủ nhật")
PERSON_BEFORE = set("anh chị em cô chú bác ông bà bé con cháu bạn cho với gửi nhắn gọi của là và tên".split())
ORDINAL_BEFORE = set("cái lần người bước điều ý số tầng phần".split())
MAX_LINES = 4

TIME_OF_DAY = r"(?:sáng|chiều|tối|trưa|đêm|khuya)"
WEEKDAY = re.compile(r"(?<!\w)(?:thứ (hai|ba|tư|năm|sáu|bảy|[2-7])|(chủ nhật))(?!\w)"
                     r"(?: (tuần này|tuần sau|tuần tới|này|tới))?(?!\w)", re.IGNORECASE)
TOMORROW = re.compile(r"(?<!\w)(?:(?:ngày|" + TIME_OF_DAY + r") mai|mai " + TIME_OF_DAY + r"|mai)(?!\w)")
SENTENCE_START_MAI = re.compile(r"(?:^|[.!?]\s+)(Mai)(?= (?:nếu|mà|mưa|trời|tớ|tôi|mình)(?!\w))")


def _previous_word(text, start):
    words = re.findall(r"\w+", text[:start])
    return words[-1].lower() if words else ""


def _tomorrow_mentions(text):
    for m in TOMORROW.finditer(text):
        if m.group(0) == "mai" and _previous_word(text, m.start()) in PERSON_BEFORE:
            continue
        yield m.group(0)
    for m in SENTENCE_START_MAI.finditer(text):
        yield m.group(1)


def _weekday_date(today, weekday, suffix):
    monday = today - dt.timedelta(days=today.weekday())
    if suffix in ("này", "tuần này"):
        return monday + dt.timedelta(days=weekday)
    if suffix in ("tuần sau", "tuần tới", "tới"):
        return monday + dt.timedelta(days=7 + weekday)
    return today + dt.timedelta(days=(weekday - today.weekday() - 1) % 7 + 1)


def date_readings(request_text: str, current_time: str) -> list[tuple[str, dt.date]]:
    """(mention, date) pairs in order of appearance, without duplicates."""
    try:
        today = dt.datetime.fromisoformat(current_time).date()
    except (TypeError, ValueError):
        return []
    found = []
    for mention in _tomorrow_mentions(request_text or ""):
        found.append((mention, today + dt.timedelta(days=1)))
    for m in WEEKDAY.finditer(request_text or ""):
        if _previous_word(request_text, m.start()) in ORDINAL_BEFORE:
            continue
        weekday = 6 if m.group(2) else WEEKDAYS[m.group(1).lower()]
        found.append((m.group(0), _weekday_date(today, weekday, (m.group(3) or "").lower())))
    out, seen = [], set()
    for mention, date in found:
        if (mention.lower(), date) not in seen:
            seen.add((mention.lower(), date))
            out.append((mention, date))
    return out[:MAX_LINES]


def date_hints(request_text: str, current_time: str) -> str:
    """Hint block, or "" when the request has no relative day words."""
    readings = date_readings(request_text, current_time)
    if not readings:
        return ""
    lines = [f'- "{mention}" => {date.isoformat()} ({NAMES[date.weekday()]})' for mention, date in readings]
    return ("DATE_READINGS (calendar dates computed from CONTEXT.current_time, unverified; use only if they fit "
            "the request)\n" + "\n".join(lines))
