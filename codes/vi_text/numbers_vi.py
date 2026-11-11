"""Spoken Vietnamese numbers, times, money and weekdays -> ranked candidates.

ASR text mixes digits ("26"), cardinals ("hai mươi sáu"), digit-by-digit readings ("hai sáu", "chín lăm", "bốn hai"),
colloquial elisions ("một trăm bảy mốt", "hai trăm năm" = 250, "hai triệu ba" = 2,300,000), money ("nửa triệu", "một
triệu rưỡi", "500k") and clock times ("bảy rưỡi", "tám giờ kém mười lăm"). `parse_numbers(text)` finds the mentions and
returns SEVERAL candidates for each ambiguous one; `pick` chooses by kind and numeric bounds (for example a schema's
minimum and maximum). Words that are also ordinary words (không, năm, ba) get a low confidence unless a unit or another
number word is next to them. Pure functions, no state, deterministic.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

DIGIT_WORDS = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5,
               "sáu": 6, "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9, "linh": 0, "lẻ": 0}
SCALES = {"nghìn": 10**3, "ngàn": 10**3, "triệu": 10**6, "tỷ": 10**9, "tỉ": 10**9}
SCALE_RANK = {"nghìn": 1, "ngàn": 1, "triệu": 2, "tỷ": 3, "tỉ": 3}
NUMBER_WORDS = set(DIGIT_WORDS) | set(SCALES) | {"mười", "mươi", "trăm"}
RUN_WORDS = NUMBER_WORDS | {"rưỡi", "giờ", "phút", "kém", "đúng", "đồng", "nửa", "thứ", "chủ", "nhật"}
AMBIGUOUS = {"không", "năm", "ba"}
WEEKDAYS = {"hai": 1, "ba": 2, "tư": 3, "bốn": 3, "năm": 4, "sáu": 5, "bảy": 6, "bẩy": 6}      # thứ hai = Monday = 1
TIME_CUES = {"sáng": "am", "trưa": "noon", "chiều": "pm", "tối": "pm", "đêm": "night"}
_DIGIT_TOKEN = re.compile(r"^\d+(?:[.,:/]\d+)*(?:k|tr|[hg]\d*|%)?$")
_TOKEN = re.compile(r"\d+(?:[.,:/]\d+)*(?:k|tr|[hg]\d*|%)?|[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class Candidate:
    value: object            # int, float, "HH:MM" or an ISO weekday number
    kind: str                # digits | decimal | cardinal | digitwise | elided | money | time | weekday
    reading: str             # how it was read
    confidence: float


@dataclass
class Mention:
    start: int               # token indexes in `tokens(text)`
    end: int
    text: str
    candidates: list[Candidate] = field(default_factory=list)

    @property
    def best(self):
        return max(self.candidates, key=lambda c: c.confidence) if self.candidates else None


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFC", text or "").lower())


# ------------------------------------------------------------------------------------------------ cardinals
def _group(toks: list[str], after_scale: bool) -> int | None:
    """0..999 from words; after a scale word the hundreds must be spoken ("không trăm linh năm")."""
    if not toks:
        return None
    if toks == ["không"]:
        return None if after_scale else 0
    value, rest, hundreds = 0, toks, False
    if len(toks) >= 2 and toks[1] == "trăm" and toks[0] in DIGIT_WORDS and toks[0] not in ("linh", "lẻ"):
        value, rest, hundreds = 100 * DIGIT_WORDS[toks[0]], toks[2:], True
        if not rest:
            return value
    elif after_scale:
        return None
    units = {w: v for w, v in DIGIT_WORDS.items() if 1 <= v <= 9}
    if rest[0] in ("linh", "lẻ"):
        return value + units[rest[1]] if hundreds and len(rest) == 2 and rest[1] in units else None
    if rest[0] == "mười":
        if len(rest) == 1:
            return value + 10
        return value + 10 + units[rest[1]] if len(rest) == 2 and rest[1] in units else None
    if len(rest) >= 2 and rest[1] == "mươi" and rest[0] in units and units[rest[0]] >= 2:
        value += 10 * units[rest[0]]
        if len(rest) == 2:
            return value
        return value + units[rest[2]] if len(rest) == 3 and rest[2] in units else None
    return value + units[rest[0]] if len(rest) == 1 and rest[0] in units and not hundreds else None


def cardinal(toks: list[str]) -> int | None:
    """Strict value of number words (variants mốt/tư/lăm/lẻ/ngàn accepted), else None."""
    if not toks or any(t not in NUMBER_WORDS for t in toks):
        return None
    total, current, last = 0, [], 4
    for tok in toks:
        if tok in SCALES:
            value = _group(current, after_scale=last != 4)
            if value is None or SCALE_RANK[tok] >= last:
                return None
            total, last, current = total + value * SCALES[tok], SCALE_RANK[tok], []
        else:
            current.append(tok)
    if current:
        value = _group(current, after_scale=last != 4)
        return None if value is None else total + value
    return total if toks[-1] in SCALES else None


def digitwise(toks: list[str]) -> str | None:
    """'hai sáu' -> '26': every token a digit word, 2..12 digits."""
    if 2 <= len(toks) <= 12 and all(t in DIGIT_WORDS for t in toks):
        return "".join(str(DIGIT_WORDS[t]) for t in toks)
    return None


def elided(toks: list[str]) -> list[tuple[int, str]]:
    """Colloquial readings with a dropped word: (value, description)."""
    out = []
    digit = {w: v for w, v in DIGIT_WORDS.items() if 1 <= v <= 9}
    if len(toks) >= 3 and toks[1] == "trăm" and toks[0] in digit:
        h = 100 * digit[toks[0]]
        rest = toks[2:]
        if len(rest) == 1 and rest[0] in digit:
            out.append((h + 10 * digit[rest[0]], "hundred + tens digit (mươi dropped)"))
        if len(rest) == 2 and rest[0] in digit and rest[1] in digit:
            out.append((h + 10 * digit[rest[0]] + digit[rest[1]], "hundred + tens + unit (mươi dropped)"))
    for scale_word, scale in (("nghìn", 1000), ("ngàn", 1000), ("triệu", 10**6)):
        if scale_word in toks[1:-1] or (scale_word in toks and toks.index(scale_word) < len(toks) - 1):
            i = toks.index(scale_word)
            head, tail = cardinal(toks[:i + 1]), toks[i + 1:]
            if head is not None and len(tail) == 1 and tail[0] in digit:
                out.append((head + digit[tail[0]] * scale // 10, f"{scale_word} + one digit of the next order"))
    return out


# ------------------------------------------------------------------------------------------------ digit tokens
def _digit_token(tok: str) -> list[Candidate]:
    if m := re.fullmatch(r"(\d{1,2}):(\d{2})", tok):
        return _times(int(m[1]), int(m[2]), "", tok)
    if m := re.fullmatch(r"(\d{1,2})[hg](\d{2})", tok):
        return _times(int(m[1]), int(m[2]), "", tok)
    if m := re.fullmatch(r"(\d+(?:[.,]\d+)?)(k|tr)", tok):
        amount = float(m[1].replace(",", ".")) * (1000 if m[2] == "k" else 10**6)
        return [Candidate(int(amount), "money", tok, 0.9)] if amount == int(amount) else []
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", tok):
        return [Candidate(int(tok.replace(".", "")), "digits", tok, 0.9)]
    if re.fullmatch(r"\d+[.,]\d+", tok):
        return [Candidate(float(tok.replace(",", ".")), "decimal", tok, 0.9)]
    if tok.isdigit():
        return [Candidate(int(tok) if len(tok) < 7 and not (len(tok) > 1 and tok[0] == "0") else tok, "digits", tok, 0.95)]
    return []


# ------------------------------------------------------------------------------------------------ times
def _times(hour: int, minute: int, cue: str, reading: str) -> list[Candidate]:
    if not (0 <= hour <= 24 and 0 <= minute <= 59):
        return []
    hour %= 24
    plain = f"{hour:02d}:{minute:02d}"
    pm = f"{(hour + 12) % 24:02d}:{minute:02d}"
    if cue == "am":
        return [Candidate(plain, "time", reading, 0.9)]
    if cue in ("pm",) and 1 <= hour <= 11:
        return [Candidate(pm, "time", reading + " (afternoon/evening)", 0.9), Candidate(plain, "time", reading, 0.3)]
    if cue == "noon":
        return [Candidate(plain if hour in (10, 11, 12) else pm, "time", reading + " (noon)", 0.85)]
    if cue == "night":
        return [Candidate(pm if 6 <= hour <= 11 else plain, "time", reading + " (night)", 0.8)]
    out = [Candidate(plain, "time", reading, 0.6)]
    if 1 <= hour <= 11:
        out.append(Candidate(pm, "time", reading + " (afternoon/evening)", 0.35))
    return out


def _time_from_words(run: list[str], cue: str) -> list[Candidate]:
    if "giờ" in run:
        i = run.index("giờ")
        h = cardinal(run[:i])
        if h is None or h > 24:
            return []
        rest = [t for t in run[i + 1:] if t not in ("đúng", "phút")]
        if not rest:
            return _times(h, 0, cue, " ".join(run))
        if rest == ["rưỡi"]:
            return _times(h, 30, cue, " ".join(run))
        if rest[0] == "kém":
            m = cardinal(rest[1:])
            return _times((h - 1) % 24, 60 - m, cue, " ".join(run)) if m and 1 <= m <= 59 else []
        m = cardinal(rest)
        if m is None and (d := digitwise(rest)) and len(d) == 2:
            m = int(d)
        return _times(h, m, cue, " ".join(run)) if m is not None and m <= 59 else []
    if len(run) >= 2 and run[-1] == "rưỡi":
        h = cardinal(run[:-1])
        if h is not None and 1 <= h <= 12:
            return [Candidate(c.value, c.kind, c.reading, c.confidence * 0.8) for c in _times(h, 30, cue, " ".join(run))]
    return []


# ------------------------------------------------------------------------------------------------ money
def _money(run: list[str]) -> list[Candidate]:
    body = [t for t in run if t != "đồng"]
    reading, has_dong = " ".join(run), "đồng" in run
    if body[:1] == ["nửa"] and len(body) == 2 and body[1] in SCALES:
        return [Candidate(SCALES[body[1]] // 2, "money", reading, 0.8)]
    half = bool(body) and body[-1] == "rưỡi"
    if half:
        body = body[:-1]
    value = cardinal(body)
    if value is None or not any(t in SCALES for t in body[-1:]) and not (half and body and body[-1] == "trăm"):
        return []
    if half:
        last = body[-1]
        bonus = SCALES[last] // 2 if last in SCALES else 50
        return [Candidate(value + bonus, "money", reading, 0.85 if last in SCALES else 0.4)]
    return [Candidate(value, "money", reading, 0.9 if has_dong else 0.75)]


# ------------------------------------------------------------------------------------------------ one run
def _split_runs(toks: list[str]):
    i = 0
    while i < len(toks):
        if toks[i] in RUN_WORDS or _DIGIT_TOKEN.match(toks[i]):
            j = i
            while j < len(toks) and (toks[j] in RUN_WORDS or _DIGIT_TOKEN.match(toks[j])):
                j += 1
            yield i, j
            i = j
        else:
            i += 1


def _words_candidates(run: list[str], cue: str) -> list[Candidate]:
    out: list[Candidate] = []
    if run[0] == "thứ" and len(run) == 2 and run[1] in WEEKDAYS:
        return [Candidate(WEEKDAYS[run[1]], "weekday", " ".join(run), 0.95)]
    if run[:2] == ["chủ", "nhật"] and len(run) == 2:
        return [Candidate(7, "weekday", "chủ nhật", 0.95)]
    out += _time_from_words(run, cue)
    out += _money(run)
    plain = [t for t in run if t in NUMBER_WORDS]
    if len(plain) == len(run):
        if (value := cardinal(run)) is not None:
            confidence = 0.2 if len(run) == 1 and run[0] in AMBIGUOUS else 0.9
            out.append(Candidate(value, "cardinal", " ".join(run), confidence))
        if (digits := digitwise(run)) is not None:
            out.append(Candidate(int(digits) if digits[0] != "0" else digits, "digitwise", " ".join(run),
                                 0.6 if len(digits) <= 3 else 0.75))
        for value, why in elided(run):
            out.append(Candidate(value, "elided", f"{' '.join(run)} ({why})", 0.5))
    return out


def parse_numbers(text: str) -> list[Mention]:
    toks = tokens(text)
    mentions = []
    for start, end in _split_runs(toks):
        run = toks[start:end]
        cue = TIME_CUES.get(toks[end], "") if end < len(toks) else ""
        candidates: list[Candidate] = []
        if len(run) == 1 and _DIGIT_TOKEN.match(run[0]):
            candidates = _digit_token(run[0])
        elif any(_DIGIT_TOKEN.match(t) for t in run):
            # digits next to words: "8 giờ kém 15", "2 triệu rưỡi", "thứ 4"
            candidates = _mixed_candidates(run, cue)
        else:
            candidates = _words_candidates(run, cue)
        if candidates:
            mentions.append(Mention(start, end, " ".join(run), sorted(candidates, key=lambda c: -c.confidence)))
    return mentions


def _mixed_candidates(run: list[str], cue: str) -> list[Candidate]:
    """Replace each digit token by its spoken form so the word parsers handle mixed runs."""
    if len(run) == 2 and re.fullmatch(r"\d+[.,]\d+", run[0]) and run[1] in SCALES:      # "1,5 triệu"
        amount = float(run[0].replace(",", ".")) * SCALES[run[1]]
        return [Candidate(int(amount), "money", " ".join(run), 0.9)] if amount == int(amount) else []
    if len(run) == 2 and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", run[0]) and run[1] == "đồng":   # "1.500.000 đồng"
        return [Candidate(int(run[0].replace(".", "")), "money", " ".join(run), 0.9)]
    spoken = []
    for t in run:
        if t.isdigit() and len(t) <= 4 and not (len(t) > 1 and t[0] == "0"):
            spoken += _spoken(int(t))
        elif _DIGIT_TOKEN.match(t):
            return []
        else:
            spoken.append(t)
    return _words_candidates(spoken, cue)


def _spoken(n: int) -> list[str]:
    names = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
    if n < 10:
        return [names[n]]
    if n < 20:
        return ["mười"] + ([] if n == 10 else ["năm" if n == 15 else names[n - 10]])
    if n < 100:
        t, u = divmod(n, 10)
        return [names[t], "mươi"] + ([] if u == 0 else ["năm" if u == 5 else names[u]])
    out: list[str] = []
    if n >= 1000:
        q, n = divmod(n, 1000)
        out += _spoken(q) + ["nghìn"]
    if n >= 100:
        q, n = divmod(n, 100)
        out += _spoken(q) + ["trăm"]
    elif out and n > 0:
        out += ["không", "trăm"]                      # 2026 = hai nghìn không trăm hai mươi sáu
    if n:
        out += (["linh"] if 0 < n < 10 and out and out[-1] == "trăm" else []) + _spoken(n)
    return out


# ------------------------------------------------------------------------------------------------ choosing
def pick(candidates: list[Candidate], *, kinds=None, lo=None, hi=None) -> Candidate | None:
    """Best candidate of the allowed kinds whose numeric value lies in [lo, hi]; None when nothing qualifies."""
    ok = []
    for c in candidates:
        if kinds and c.kind not in kinds:
            continue
        if isinstance(c.value, (int, float)) and not isinstance(c.value, bool):
            if (lo is not None and c.value < lo) or (hi is not None and c.value > hi):
                continue
        elif lo is not None or hi is not None:
            continue
        ok.append(c)
    return max(ok, key=lambda c: c.confidence) if ok else None


def is_ambiguous(candidates: list[Candidate], margin: float = 0.15) -> bool:
    """True when the two best candidates have different values and similar confidence."""
    ranked = sorted(candidates, key=lambda c: -c.confidence)
    return len(ranked) > 1 and ranked[0].value != ranked[1].value and ranked[0].confidence - ranked[1].confidence < margin
