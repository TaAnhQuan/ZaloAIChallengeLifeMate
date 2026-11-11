"""ASR metrics for the critical slots (numbers, times, money, names). Dev tool, never imported by the ASR library.

Everything here works on text only:

* `spoken_form(text)`      digits -> Vietnamese words ("8 giờ kém 15" -> "tám giờ kém mười lăm"). Ambiguous digit
                           tokens (brands, phone numbers, bare "24h") are never guessed; they are returned in a list.
* `spoken_to_digits(text)` the reverse direction for display and round-trip tests (not used by the metrics).
* `canonical_tokens(text)` the comparison form: spoken numbers, NFC, lowercase, no punctuation, and the spelling
                           variants merged (mốt=một, lăm=năm, tư=bốn after a number, lẻ=linh, ngàn=nghìn, tỉ=tỷ).
* `clip_metrics`           raw WER (project metric), normalized WER, CER, critical-token errors.
* `slot_recovery`          are the gold slots still recoverable from an ASR text?

Raw WER stays exactly `codes.asr_tools.metrics` (lowercase, NFC, no punctuation); normalized WER uses the canonical form
on both sides, so inconsistent gold (42 vs bốn mươi hai) is not counted as an ASR error.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from codes.asr_tools.metrics import normalize as raw_normalize

# ---------------------------------------------------------------------------------------------- number words
DIGIT_WORDS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_DIGIT_INDEX = {w: i for i, w in enumerate(DIGIT_WORDS)}
_D19 = {w for w in DIGIT_WORDS[1:]}
_D29 = {w for w in DIGIT_WORDS[2:]}
SCALE_WORDS = {"nghìn": 10**3, "triệu": 10**6, "tỷ": 10**9}
_SCALE_RANK = {"nghìn": 1, "triệu": 2, "tỷ": 3}
VARIANTS = {"mốt": "một", "lăm": "năm", "lẻ": "linh", "ngàn": "nghìn", "tỉ": "tỷ", "rưởi": "rưỡi"}
NUMBER_CANON = frozenset(DIGIT_WORDS) | {"mười", "mươi", "trăm", "linh", "nghìn", "triệu", "tỷ"}
_NUMBER_LIKE = NUMBER_CANON | set(VARIANTS) | {"tư"}
CRITICAL_WORDS = NUMBER_CANON | {"rưỡi", "kém", "giờ", "phút", "thứ", "chủ", "nhật", "đồng"}
_SPAN_WORDS = NUMBER_CANON | {"rưỡi", "kém", "giờ", "phút", "giây", "đồng", "độ", "phần", "thứ", "tháng", "ngày", "chủ", "nhật"}


def int_to_spoken(n: int) -> str:
    """Standard spoken reading of 0 <= n < 10**12 (21 -> hai mươi mốt, 25 -> hai mươi lăm, 105 -> một trăm linh năm)."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0 or n >= 10**12:
        raise ValueError(f"unsupported number: {n!r}")
    if n == 0:
        return "không"
    groups = []
    for _ in range(4):
        n, g = divmod(n, 1000)
        groups.append(g)
    words = []
    higher = False
    for rank in (3, 2, 1, 0):
        g = groups[rank]
        if g:
            words += _read_group(g, pad=higher)
            if rank:
                words.append(("tỷ", "triệu", "nghìn")[3 - rank])
            higher = True
    return " ".join(words)


def _read_group(n: int, pad: bool) -> list[str]:
    h, rest = divmod(n, 100)
    t, u = divmod(rest, 10)
    words: list[str] = []
    if h or pad:
        words += [DIGIT_WORDS[h], "trăm"]
    if t == 0:
        if u:
            if h or pad:
                words.append("linh")
            words.append(DIGIT_WORDS[u])
    elif t == 1:
        words.append("mười")
        if u:
            words.append("lăm" if u == 5 else DIGIT_WORDS[u])
    else:
        words += [DIGIT_WORDS[t], "mươi"]
        if u:
            words.append("mốt" if u == 1 else "tư" if u == 4 else "lăm" if u == 5 else DIGIT_WORDS[u])
    return words


def amount_spoken(n: int) -> str:
    """Money/quantity reading with a half: 1_500_000 -> một triệu rưỡi, 2_500 -> hai nghìn rưỡi."""
    if n >= 10**6 and n % 10**6 == 500_000:
        return f"{int_to_spoken(n // 10**6)} triệu rưỡi"
    if 1000 <= n < 10**6 and n % 1000 == 500:
        return f"{int_to_spoken(n // 1000)} nghìn rưỡi"
    return int_to_spoken(n)


def _parse_group(toks: list[str], needs_hundreds: bool) -> int | None:
    if not toks:
        return None
    if toks == ["không"]:
        return 0 if not needs_hundreds else None
    val, rest, had_hundreds = 0, toks, False
    if len(toks) >= 2 and toks[1] == "trăm" and toks[0] in _DIGIT_INDEX:
        val, rest, had_hundreds = 100 * _DIGIT_INDEX[toks[0]], toks[2:], True
        if not rest:
            return val
    elif needs_hundreds:
        return None
    if rest[0] == "linh":
        if not had_hundreds or len(rest) != 2 or rest[1] not in _D19:
            return None
        return val + _DIGIT_INDEX[rest[1]]
    if rest[0] == "mười":
        if len(rest) == 1:
            return val + 10
        return val + 10 + _DIGIT_INDEX[rest[1]] if len(rest) == 2 and rest[1] in _D19 else None
    if len(rest) >= 2 and rest[1] == "mươi" and rest[0] in _D29:
        val += 10 * _DIGIT_INDEX[rest[0]]
        if len(rest) == 2:
            return val
        return val + _DIGIT_INDEX[rest[2]] if len(rest) == 3 and rest[2] in _D19 else None
    if len(rest) == 1 and rest[0] in _D19 and not had_hundreds:     # "một trăm năm" (colloquial 150) is refused
        return val + _DIGIT_INDEX[rest[0]]
    return None


def parse_cardinal(tokens) -> int | None:
    """Strict reading of number words as an integer; None when the words are not one well-formed number."""
    toks = [VARIANTS.get(t, t) for t in tokens]
    toks = ["bốn" if t == "tư" else t for t in toks]
    if not toks:
        return None
    total, current, last_rank = 0, [], 4
    for tok in toks:
        if tok in SCALE_WORDS:
            value = _parse_group(current, needs_hundreds=last_rank != 4)
            rank = _SCALE_RANK[tok]
            if value is None or rank >= last_rank:
                return None
            total, last_rank, current = total + value * SCALE_WORDS[tok], rank, []
        else:
            current.append(tok)
    if current:
        value = _parse_group(current, needs_hundreds=last_rank != 4)
        if value is None:
            return None
        total += value
    elif not toks or toks[-1] not in SCALE_WORDS:
        return None
    return total


def spoken_to_digits(text: str) -> str:
    """Replace runs of number words by digits ("tám giờ mười lăm" -> "8 giờ 15"). Display and round trips only:
    "năm nay" becomes "5 nay", so the metrics never use this direction."""
    tokens = text.split()
    out, i = [], 0
    while i < len(tokens):
        if tokens[i].lower() not in _NUMBER_LIKE:
            out.append(tokens[i])
            i += 1
            continue
        j = i
        while j < len(tokens) and tokens[j].lower() in _NUMBER_LIKE:
            j += 1
        k = j
        while k > i:
            value = parse_cardinal([t.lower() for t in tokens[i:k]])
            if value is not None:
                out.append(str(value))
                i = k
                break
            k -= 1
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


# ---------------------------------------------------------------------------------------------- digits -> words
_NUMTOK = re.compile(r"(?<![\w.,:/°%])(\d+(?:[.,:/]\d+)*)(k|tr|[hg]\d*|%|°[cC]?|đ)?(?!\w)", re.I)
_QUANT_NEXT = frozenset(SCALE_WORDS) | {"ngàn", "tỉ", "đồng", "phần", "độ", "phút", "giây", "giờ", "tiếng", "ngày"}
_SCALE_AMOUNT = {"nghìn": 10**3, "ngàn": 10**3, "triệu": 10**6, "tỷ": 10**9, "tỉ": 10**9}


def _cardinal(n: int, prev: str) -> str:
    if prev in ("thứ", "tháng") and n == 4:
        return "tư"
    return int_to_spoken(n)


def _minutes(mm: str) -> str:
    n = int(mm)
    return f"linh {DIGIT_WORDS[n]}" if n < 10 else int_to_spoken(n)


def _time(h: str, m: str) -> str | None:
    hh, mm = int(h), int(m)
    if hh > 24 or mm > 59:
        return None
    return f"{int_to_spoken(hh)} giờ" + ("" if mm == 0 else f" {_minutes(m)}")


def _decimal(num: str) -> Decimal | None:
    try:
        return Decimal(num.replace(",", "."))
    except InvalidOperation:
        return None


def _convert(num: str, suffix: str, nxt: str, prev: str):
    """(spoken text, consumes the following word) or None for an ambiguous token."""
    suffix = suffix.lower()
    if suffix.startswith("°"):
        return (int_to_spoken(int(num)) + " độ" + (" c" if suffix.endswith("c") else ""), False) if num.isdigit() else None
    if suffix == "%":
        return (int_to_spoken(int(num)) + " phần trăm", False) if num.isdigit() else None
    if suffix in ("k", "tr"):
        value = _decimal(num) if not re.fullmatch(r"\d{1,3}(\.\d{3})+", num) else Decimal(num.replace(".", ""))
        amount = value * (1000 if suffix == "k" else 10**6) if value is not None else None
        return (amount_spoken(int(amount)), False) if amount is not None and amount == int(amount) else None
    if suffix == "đ":
        value = int(num.replace(".", "")) if re.fullmatch(r"\d{1,3}(\.\d{3})+|\d+", num) else None
        return (int_to_spoken(value) + " đồng", False) if value is not None and value < 10**12 else None
    if re.fullmatch(r"[hg]\d{2}", suffix) and num.isdigit() and len(num) <= 2:
        spoken = _time(num, suffix[1:])
        return (spoken, False) if spoken else None
    if suffix:                                                       # bare "24h", "8h3": brand or unclear
        return None
    t = re.fullmatch(r"(\d{1,2}):(\d{2})", num)
    if t:
        spoken = _time(t[1], t[2])
        return (spoken, False) if spoken else None
    d = re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?", num)
    if d:
        day, month = int(d[1]), int(d[2])
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return None
        spoken = f"{int_to_spoken(day)} tháng {_cardinal(month, 'tháng')}"
        return (spoken + (f" năm {int_to_spoken(int(d[3]))}" if d[3] else ""), False)
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", num):
        return int_to_spoken(int(num.replace(".", ""))), False
    if re.fullmatch(r"\d+[.,]\d+", num):
        value = _decimal(num)
        if nxt in _SCALE_AMOUNT and value is not None:
            amount = value * _SCALE_AMOUNT[nxt]
            return (amount_spoken(int(amount)), True) if amount == int(amount) else None
        whole, frac = re.split(r"[.,]", num)
        if len(num) > 12 or len(frac) > 3:
            return None
        frac_words = int_to_spoken(int(frac)) if frac[0] != "0" and len(frac) <= 2 else " ".join(DIGIT_WORDS[int(c)] for c in frac)
        return f"{int_to_spoken(int(whole))} phẩy {frac_words}", False
    if num.isdigit():
        if (len(num) > 1 and num[0] == "0") or len(num) >= 7:
            return None                                              # leading zero or phone-like
        if len(num) >= 3 and not (nxt in _QUANT_NEXT or (len(num) == 4 and prev == "năm")):
            return None                                              # house number, brand, id
        return _cardinal(int(num), prev), False
    return None


def spoken_form(text: str) -> tuple[str, list[str]]:
    """Digits -> words. Returns (text, ambiguous tokens left unchanged). Other characters are kept as they are."""
    out, flagged, pos = [], [], 0
    for m in _NUMTOK.finditer(text):
        if m.start() < pos:
            continue
        rest = text[m.end():]
        next_match = re.match(r"\s+([^\W\d_]+)", rest)
        nxt = next_match.group(1).lower() if next_match else ""
        prev_match = re.search(r"([^\W\d_]+)\s*$", text[:m.start()])
        prev = prev_match.group(1).lower() if prev_match else ""
        converted = _convert(m.group(1), m.group(2) or "", nxt, prev)
        if converted is None:
            flagged.append(m.group(0))
            continue
        spoken, consume = converted
        out.append(text[pos:m.start()])
        out.append(spoken)
        pos = m.end() + (next_match.end() if consume else 0)
    out.append(text[pos:])
    return "".join(out), flagged


# ---------------------------------------------------------------------------------------------- canonical form
def canonical_tokens(text: str) -> list[str]:
    spoken, _ = spoken_form(text or "")
    tokens = raw_normalize(spoken).split()
    out = []
    for i, tok in enumerate(tokens):
        if tok == "tư":
            prev = out[i - 1] if i else ""
            tok = "bốn" if prev in NUMBER_CANON or prev in ("thứ", "tháng") else tok
        out.append(VARIANTS.get(tok, tok))
    return out


def canonical_text(text: str) -> str:
    return " ".join(canonical_tokens(text))


# ---------------------------------------------------------------------------------------------- edit distance
def alignment(ref: list[str], hyp: list[str]):
    """Edit-distance backtrace: list of (op, ref_index, hyp_index), op in ok|sub|del|ins. Ties prefer match/sub, then del."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    return ops[::-1]


def edit_count(ref, hyp) -> int:
    """Levenshtein distance between two sequences (words or characters)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


_AMBIGUOUS = frozenset({"không", "năm", "ba"})          # also negation / year / father, so they need a number nearby
_UNITS = frozenset({"giờ", "phút", "giây", "ngày", "tháng", "tuổi", "độ", "đồng", "phần", "thứ", "kém", "rưỡi", "tiếng", "lần"})
_CERTAIN_NUMBER = NUMBER_CANON - _AMBIGUOUS


def _has_digit(token: str) -> bool:
    return any(c.isdigit() for c in token)


def critical_mask(tokens: list[str]) -> list[bool]:
    """Which canonical tokens are critical: numbers, clock words, money units, weekdays. Words with other meanings count
    only in a number context, so "không" (no), "bây giờ" (now), "đồng nghiệp" (colleague), "bác Ba", "năm nay" and
    "thứ gì" are not critical."""
    n = len(tokens)
    mask = []
    for i, tok in enumerate(tokens):
        prev, nxt = tokens[i - 1] if i else "", tokens[i + 1] if i + 1 < n else ""
        if _has_digit(tok) or tok in _CERTAIN_NUMBER or tok == "rưỡi":
            mask.append(True)
        elif tok in _AMBIGUOUS:
            mask.append(any(t in _CERTAIN_NUMBER or t in _UNITS or _has_digit(t) for t in (prev, nxt)))
        elif tok in ("giờ", "phút", "đồng"):
            mask.append(prev in NUMBER_CANON or _has_digit(prev))
        elif tok == "kém":
            mask.append(nxt in NUMBER_CANON or _has_digit(nxt))
        elif tok == "thứ":
            mask.append(nxt in NUMBER_CANON or nxt == "tư" or _has_digit(nxt))
        elif tok == "chủ":
            mask.append(nxt == "nhật")
        elif tok == "nhật":
            mask.append(prev == "chủ")
        else:
            mask.append(False)
    return mask


def is_critical(token: str) -> bool:
    """Context-free check (used for single tokens only); `critical_mask` is what the metrics use."""
    return token in CRITICAL_WORDS or _has_digit(token)


def clip_metrics(ref_text: str, hyp_text: str) -> dict:
    raw_ref, raw_hyp = raw_normalize(ref_text).split(), raw_normalize(hyp_text).split()
    ref, hyp = canonical_tokens(ref_text), canonical_tokens(hyp_text)
    ops = alignment(ref, hyp)
    mask = critical_mask(ref)
    crit_total = sum(mask)
    crit_wrong = sum(1 for op, i, _ in ops if i is not None and op != "ok" and mask[i])
    ref_chars, hyp_chars = " ".join(ref), " ".join(hyp)
    return {"raw_edits": edit_count(raw_ref, raw_hyp), "raw_words": len(raw_ref),
            "norm_edits": sum(op != "ok" for op, _, _ in ops), "norm_words": len(ref),
            "cer_edits": edit_count(ref_chars, hyp_chars), "cer_chars": len(ref_chars),
            "crit_total": crit_total, "crit_wrong": crit_wrong}


# ---------------------------------------------------------------------------------------------- slots
_ID_LIKE = re.compile(r"^(?:[a-z]+_\d+|\d{4}-\d{2}-\d{2}.*|\d{1,2}:\d{2}(?::\d{2})?)$")


def _string_leaves(value, key=""):
    if isinstance(value, str):
        yield key, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _string_leaves(v, k)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _string_leaves(v, key)


def _find(seq: list[str], sub: list[str]) -> int:
    n = len(sub)
    return next((i for i in range(len(seq) - n + 1) if seq[i:i + n] == sub), -1) if n else -1


def token_f1(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    common = sum(min(a.count(t), b.count(t)) for t in set(a))
    if not common:
        return 0.0
    p, r = common / len(b), common / len(a)
    return 2 * p * r / (p + r)


def literal_slots(gold_text: str, tool_calls) -> list[dict]:
    """String arguments of the gold calls that appear verbatim (canonical form) in the gold request transcript."""
    gold = canonical_tokens(gold_text)
    slots, seen = [], set()
    for call in tool_calls or []:
        for key, value in _string_leaves(call.get("arguments", {})):
            if not value.strip() or _ID_LIKE.match(value.strip().lower()):
                continue
            tokens = canonical_tokens(value)
            if tokens and _find(gold, tokens) >= 0 and (call.get("name"), key, tuple(tokens)) not in seen:
                seen.add((call.get("name"), key, tuple(tokens)))
                slots.append({"tool": call.get("name"), "key": key, "value": value, "tokens": tokens})
    return slots


def numeric_spans(tokens: list[str]) -> list[list[str]]:
    """Maximal runs of number/time/money/weekday words, trimmed to critical tokens (see `critical_mask`)."""
    mask = critical_mask(tokens)
    spans, start = [], None
    for i in range(len(tokens) + 1):
        inside = i < len(tokens) and (tokens[i] in _SPAN_WORDS or _has_digit(tokens[i]))
        if inside and start is None:
            start = i
        elif not inside and start is not None:
            lo, hi = start, i
            while lo < hi and not mask[lo]:
                lo += 1
            while hi > lo and not mask[hi - 1]:
                hi -= 1
            if lo < hi:
                spans.append(tokens[lo:hi])
            start = None
    return spans


def slot_recovery(gold_text: str, tool_calls, hyp_texts) -> dict:
    """Counts of gold slots recoverable from the ASR text. `hyp_texts` is one string or a list of candidates (n-best):
    a slot counts as recovered when any candidate contains it."""
    if isinstance(hyp_texts, str):
        hyp_texts = [hyp_texts]
    hyps = [canonical_tokens(h) for h in hyp_texts]
    lits = literal_slots(gold_text, tool_calls)
    spans = numeric_spans(canonical_tokens(gold_text))
    exact = fuzzy = 0
    detail = []
    for slot in lits:
        n = len(slot["tokens"])
        ok_exact = any(_find(h, slot["tokens"]) >= 0 for h in hyps)
        ok_fuzzy = ok_exact or any(token_f1(slot["tokens"], h[i:i + w]) > 0.6
                                   for h in hyps for w in (n - 1, n, n + 1) if w > 0 for i in range(max(1, len(h) - w + 1)))
        exact += ok_exact
        fuzzy += ok_fuzzy
        detail.append({"tool": slot["tool"], "key": slot["key"], "value": slot["value"], "exact": ok_exact, "fuzzy": ok_fuzzy})
    span_ok = sum(any(_find(h, span) >= 0 for h in hyps) for span in spans)
    return {"literal_total": len(lits), "literal_exact": exact, "literal_fuzzy": fuzzy,
            "span_total": len(spans), "span_ok": span_ok, "literal_detail": detail}
