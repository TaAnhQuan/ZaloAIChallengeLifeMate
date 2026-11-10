"""Optional prompt hint: deterministic readings of numbers, times, money and weekdays heard in the request.

Only mentions that are easy to misread are listed (digit-by-digit, elided, money, clock and weekday forms); plain digits and
plain cardinals are left to the model. Default OFF everywhere (`--number-hints`). The hint says it is unverified.
"""
from __future__ import annotations

from .numbers_vi import Candidate, parse_numbers

MAX_MENTIONS = 6
SKIP_KINDS = {"digits", "cardinal", "decimal"}
LOW_CONFIDENCE = 0.3


def _readings(candidates: list[Candidate], limit: int = 2) -> str:
    seen, out = set(), []
    for c in sorted(candidates, key=lambda c: -c.confidence):
        if c.confidence < LOW_CONFIDENCE or c.value in seen:
            continue
        seen.add(c.value)
        out.append(f"{c.kind} {c.value}" if c.kind in ("weekday", "money", "elided", "digitwise") else str(c.value))
        if len(out) == limit:
            break
    return " | ".join(out)


def number_hints(request_text: str) -> str:
    """Hint block for `request_text`, or "" when there is nothing worth saying."""
    lines = []
    for mention in parse_numbers(request_text):
        best = mention.best
        if best is None or (best.kind in SKIP_KINDS and len({c.value for c in mention.candidates}) == 1):
            continue
        if best.kind in SKIP_KINDS and best.confidence < LOW_CONFIDENCE:
            continue
        readings = _readings(mention.candidates)
        if readings:
            lines.append(f'- "{mention.text}" => {readings}')
        if len(lines) == MAX_MENTIONS:
            break
    if not lines:
        return ""
    return ("NUMBER_READINGS (deterministic parse of the transcript, unverified; times are 24h, weekday Mon=1; "
            "use only if they fit the request)\n" + "\n".join(lines))
