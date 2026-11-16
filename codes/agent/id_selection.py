"""Choosing the right row for an ID argument (Q4, plans/agent/Q4_ID_SELECTION.md).

Three opt-in controls, all off by default, built on supplied observations only (no state files, no labels):

- ``rank`` / ``IdSelector.hint``: after a read returns a list of rows, name the rows that best match the request
  (amount, date, superlative, name overlap). A hint appended to the tool message; the model still decides.
- ``IdLookupPolicy`` / ``IdSelector.needs_lookup``: tools whose gold calls nearly always follow a list lookup in the
  training pool; if the model writes without a lookup in this run, it is told which read to call first.
- ``IdSelector.check``: the row the model chose is scored against its sibling rows; when another row matches the
  request clearly better, the model gets feedback once (or the event is only logged in ``audit`` mode).

Rows are dicts with a string ``id`` inside the lists of a tool result. Cue weights are fixed constants chosen from
the training pool (see ``codes/evaluation/id_selection_eval.py``); validation never tuned them.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import re
import unicodedata

from .date_hints import date_readings
from .guards import reference_values

POLICY_VERSION = 1
MODES = ("off", "audit", "feedback")

MIN_SCORE = 2.0            # a row must reach this to be called a match
HINT_BAND = 1.0            # rows within this distance of the best score are listed together
CHECK_MARGIN = 2.0         # chosen row is inconsistent when the best row beats it by this much
MAX_HINT_ROWS = 3
MAX_ROWS = 40              # lists longer than this are not ranked (cost and noise)

_STOP_WORDS = """cho của tôi anh chị em mình giúp giùm dùm nhé nha nhá đi rồi và là cái gói vé với để này đó ấy nữa luôn
lại thì mà ơi ạ nghe nghen vậy thế có không được trong ngày tháng năm hôm nay mai bằng từ đến một hai ba các những
việc cần muốn phải xin vui lòng làm hộ giúp hãy cứ còn nếu thôi chứ vẫn đã sẽ đang bị""".split()

MONEY_KEYS = ("price", "amount", "value", "cost", "fee", "total", "balance")
DATE_KEYS = ("due_date", "next_billing", "date", "depart", "start", "deadline", "expires", "time")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")

HIGH = re.compile(r"(?<!\w)(đắt hơn|đắt nhất|cao nhất|nhiều nhất|lớn nhất|mắc nhất|mắc hơn)(?!\w)")
LOW = re.compile(r"(?<!\w)(rẻ hơn|rẻ nhất|thấp nhất|ít nhất|nhỏ nhất)(?!\w)")
NEAREST = re.compile(r"(?<!\w)(gần nhất)(?!\w)")
EARLIEST = re.compile(r"(?<!\w)(sớm nhất|đầu tiên|cũ nhất)(?!\w)")
LATEST = re.compile(r"(?<!\w)(muộn nhất|trễ nhất|xa nhất|cuối cùng|mới nhất)(?!\w)")


def fold(text) -> str:
    """Lower-case, accent-free, punctuation-free text for matching."""
    text = unicodedata.normalize("NFD", str(text)).replace("đ", "d").replace("Đ", "d")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text).split())


STOP = {fold(word) for word in _STOP_WORDS}      # compared with folded tokens


def _flatten(row, prefix=""):
    for key, value in row.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from _flatten(value, path)
        elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
            yield path, value


def _is_id_key(path: str) -> bool:
    last = path.rsplit(".", 1)[-1]
    return last == "id" or last.endswith("_id")


def _fields(row):
    return [(path, value) for path, value in _flatten(row) if not _is_id_key(path)]


def _numbers(request_text: str) -> set:
    from codes.vi_text.numbers_vi import parse_numbers
    values = set()
    for mention in parse_numbers(request_text):
        for candidate in mention.candidates:
            if isinstance(candidate.value, (int, float)) and candidate.kind in ("digits", "money", "cardinal", "decimal"):
                values.add(candidate.value)
    return values


def _date_of(row):
    flat = dict(_flatten(row))
    for key in DATE_KEYS:
        for path, value in flat.items():
            if path.rsplit(".", 1)[-1] == key and isinstance(value, str) and ISO_DATE.match(value):
                return dt.date.fromisoformat(value[:10])
    return None


def _money_of(row):
    flat = dict(_flatten(row))
    for key in MONEY_KEYS:
        for path, value in flat.items():
            if path.rsplit(".", 1)[-1] == key and isinstance(value, (int, float)) and not isinstance(value, bool):
                return value
    return None


def _unique_extreme(values, pick):
    present = {i: v for i, v in enumerate(values) if v is not None}
    if len(present) < 2:
        return None
    best = pick(present.values())
    winners = [i for i, v in present.items() if v == best]
    return winners[0] if len(winners) == 1 else None


def score_rows(request_text: str, rows: list[dict], current_time: str | None = None, lexicon=None, app: str = ""):
    """(scores, cues): per-row score and the names of the cues that fired for it.

    ``lexicon`` maps (app, field, value) to request words learned from the training pool ("điện" -> type=electricity).
    """
    n = len(rows)
    text = fold(request_text)
    padded = f" {text} "
    request_tokens = {t for t in text.split() if t not in STOP and len(t) > 1}
    scores, cues = [0.0] * n, [[] for _ in range(n)]
    fields = [_fields(row) for row in rows]
    # token weights: a token shared by every row cannot tell rows apart
    token_df = {}
    for row_fields in fields:
        tokens = {t for _, v in row_fields if isinstance(v, str) for t in fold(v).split()}
        for t in tokens:
            token_df[t] = token_df.get(t, 0) + 1
    numbers = _numbers(request_text)
    request_dates = {d for _, d in date_readings(request_text, current_time or "")}
    for i, row_fields in enumerate(fields):
        text_hit = 0.0
        for path, value in row_fields:
            if isinstance(value, str):
                folded = fold(value)
                if not folded or ISO_DATE.match(value):
                    continue
                tokens = [t for t in folded.split() if t not in STOP]
                # a token only one row has is full evidence; one shared by every row is none
                weights = [1 - (token_df.get(t, 1) - 1) / max(n - 1, 1) for t in tokens]
                if not tokens or sum(weights) <= 0:
                    continue
                if f" {folded} " in padded and len(folded) > 2:
                    text_hit += 1.5 + 1.5 * max(weights)
                else:
                    hits = sorted((w for t, w in zip(tokens, weights) if t in request_tokens), reverse=True)
                    if hits:
                        text_hit += 2.5 * hits[0] + 1.0 * sum(hits[1:])
            elif isinstance(value, (int, float)) and value >= 1000 and value in numbers:
                scores[i] += 4.0
                cues[i].append("amount")
        if text_hit > 0:
            scores[i] += min(text_hit, 4.5)
            cues[i].append("name")
        if lexicon:
            for path, value in row_fields:
                if isinstance(value, str) and any(
                        f" {w} " in padded for w in lexicon.get((app, path.rsplit(".", 1)[-1], value), ())):
                    scores[i] += 3.0
                    cues[i].append("category")
                    break
        row_date = _date_of(rows[i])
        if row_date is not None and row_date in request_dates:
            scores[i] += 3.0
            cues[i].append("date")
    money = [_money_of(row) for row in rows]
    dates = [_date_of(row) for row in rows]
    today = None
    try:
        today = dt.datetime.fromisoformat(current_time).date() if current_time else None
    except ValueError:
        pass

    def credit(index, cue):
        if index is not None:
            scores[index] += 3.0
            cues[index].append(cue)

    if HIGH.search(request_text.lower()):
        credit(_unique_extreme(money, max), "highest")
    if LOW.search(request_text.lower()):
        credit(_unique_extreme(money, min), "lowest")
    if NEAREST.search(request_text.lower()) and today is not None:
        gaps = [(d - today).days if d is not None else None for d in dates]
        upcoming = [g if g is not None and g >= 0 else None for g in gaps]
        # the nearest upcoming row; with fewer than two upcoming rows, the nearest in either direction
        credit(_unique_extreme(upcoming if sum(g is not None for g in upcoming) >= 2 else
                               [abs(g) if g is not None else None for g in gaps], min), "nearest")
    if EARLIEST.search(request_text.lower()):
        credit(_unique_extreme(dates, min), "earliest")
    if LATEST.search(request_text.lower()):
        credit(_unique_extreme(dates, max), "latest")
    return scores, cues


def matches(request_text: str, rows: list[dict], current_time: str | None = None, lexicon=None, app: str = ""):
    """Rows matching the request clearly: [(index, score, cues)], best first; [] when nothing stands out."""
    if not 2 <= len(rows) <= MAX_ROWS:
        return []
    scores, cues = score_rows(request_text, rows, current_time, lexicon, app)
    best = max(scores)
    if best < MIN_SCORE:
        return []
    chosen = [i for i in sorted(range(len(rows)), key=lambda i: -scores[i]) if scores[i] >= best - HINT_BAND]
    if len(chosen) > MAX_HINT_ROWS or len(chosen) >= len(rows):
        return []
    return [(i, scores[i], cues[i]) for i in chosen]


def _lists(result):
    """Row lists (dicts with a string id) inside a tool result, one per collection key."""
    if not isinstance(result, dict) or result.get("ok") is not True:
        return
    for key, value in result.items():
        if isinstance(value, list) and value and all(isinstance(v, dict) and isinstance(v.get("id"), str) for v in value):
            yield key, value


def _brief(row) -> str:
    parts = [f"{path.rsplit('.', 1)[-1]}={value}" for path, value in _fields(row)
             if not (isinstance(value, str) and len(value) > 40)][:5]
    return f'{row["id"]} (' + ", ".join(parts) + ")"


class IdCues:
    """Per-tool gate and category lexicon learned from the training pool (codes/evaluation/id_selection_build.py)."""

    def __init__(self, document):
        if not isinstance(document, dict) or document.get("version") != POLICY_VERSION:
            raise ValueError(f"id cues version must be {POLICY_VERSION}")
        tools, lexicon = document.get("tools"), document.get("lexicon")
        if not isinstance(tools, dict) or not isinstance(lexicon, list):
            raise ValueError("id cues need a tools object and a lexicon list")
        self.hint_tools = frozenset(n for n, e in tools.items() if e.get("hint"))
        self.tools = frozenset(n for n, e in tools.items() if e.get("check"))      # consistency check gate
        self.apps = frozenset(name.split(".", 1)[0] for name in self.hint_tools)
        self.lexicon = {}
        for entry in lexicon:
            if not all(isinstance(entry.get(k), str) and entry[k] for k in ("app", "field", "value"))                     or not isinstance(entry.get("words"), list) or not entry["words"]:
                raise ValueError("bad id cues lexicon entry")
            self.lexicon[(entry["app"], entry["field"], entry["value"])] = tuple(entry["words"])
        self.document = document

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


class IdLookupPolicy:
    """Tools that gold calls only after a same-app list lookup (built by codes/evaluation/id_lookup_policy_build.py)."""

    def __init__(self, document):
        if not isinstance(document, dict) or document.get("version") != POLICY_VERSION:
            raise ValueError(f"id lookup policy version must be {POLICY_VERSION}")
        tools = document.get("tools")
        if not isinstance(tools, dict):
            raise ValueError("id lookup policy needs a tools object")
        for name, entry in tools.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("lookup"), str) or not entry["lookup"]:
                raise ValueError(f"id lookup policy entry for {name} needs a lookup tool name")
            if entry["lookup"].split(".", 1)[0] != name.split(".", 1)[0]:
                raise ValueError(f"lookup tool of {name} must belong to the same app")
        self.lookup = {name: list(entry.get("lookups") or [entry["lookup"]]) for name, entry in tools.items()}
        self.document = document

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


class IdSelector:
    """One per sample, like ActionGuard. Records rows seen, answers hint / lookup / consistency questions."""

    def __init__(self, request, *, cues=None, candidates=False, lookup_policy=None, consistency="off"):
        if consistency not in MODES:
            raise ValueError("unknown id consistency mode")
        if (candidates or consistency != "off") and cues is None:
            raise ValueError("id candidates and id consistency need an id cues file")
        self.text = request.request_text
        self.now = (request.context or {}).get("current_time")
        self.tools = {tool["name"]: tool for tool in request.tools}
        self.cues = cues
        self.candidates = candidates
        self.policy = lookup_policy
        self.mode = consistency
        self.lists = []                  # [(source, key, rows)] oldest first; source is "history" or "run"
        self.run_reads = set()           # apps with a successful read in this run
        self.asked_lookup = set()
        self.asked_consistency = set()
        for turn in request.history:
            if turn.get("role") == "assistant":
                for call, result in zip(turn.get("tool_calls", []), turn.get("tool_results", [])):
                    self.observe(call["name"], call["arguments"], result, historical=True)

    def observe(self, name, arguments, result, *, historical=False):
        for key, rows in _lists(result):
            self.lists.append(("history" if historical else "run", key, rows))
        if not historical and self.tools.get(name, {}).get("kind") == "read" and isinstance(result, dict) \
                and result.get("ok") is True:
            self.run_reads.add(name.split(".", 1)[0])

    def hint(self, name, result):
        """Text to append to the tool message after a read, or None."""
        if not self.candidates or self.tools.get(name, {}).get("kind") != "read":
            return None
        app = name.split(".", 1)[0]
        if app not in self.cues.apps:
            return None
        lines = []
        for _, rows in _lists_of(result):
            found = matches(self.text, rows, self.now, self.cues.lexicon, app)
            if found:
                lines.append("; ".join(f'{_brief(rows[i])} [{", ".join(c) or "match"}]' for i, _, c in found))
        if not lines:
            return None
        return ("CONTROLLER_HINT (gợi ý từ yêu cầu hiện tại, chưa chắc chắn; chỉ dùng nếu hợp lý)\n"
                "Dòng khớp nhất: " + " | ".join(lines))

    def needs_lookup(self, name):
        """Read tools to call first (list), once per tool per sample, when the policy says this write needs a lookup."""
        if self.policy is None or name in self.asked_lookup:
            return None
        lookups = [t for t in self.policy.lookup.get(name, []) if t in self.tools]
        if not lookups or name.split(".", 1)[0] in self.run_reads:
            return None
        self.asked_lookup.add(name)
        return lookups

    def check(self, name, arguments):
        """Consistency finding for the ID arguments of a write: dict with the better row, or None."""
        if self.mode == "off" or self.tools.get(name, {}).get("kind") != "write" or name not in self.cues.tools:
            return None
        app = name.split(".", 1)[0]
        for path, namespace, value in reference_values(self.tools[name].get("parameters", {}), arguments):
            if not isinstance(value, str) or (name, path) in self.asked_consistency:
                continue
            for source, _, rows in reversed(self.lists):
                ids = [row["id"] for row in rows]
                if value not in ids or not 2 <= len(rows) <= MAX_ROWS:
                    continue
                scores, cues = score_rows(self.text, rows, self.now, self.cues.lexicon, app)
                chosen, best = ids.index(value), max(range(len(rows)), key=lambda i: scores[i])
                if scores[best] >= MIN_SCORE and best != chosen and scores[best] - scores[chosen] >= CHECK_MARGIN:
                    self.asked_consistency.add((name, path))
                    return {"error": "id_not_matching_request", "path": path, "chosen": _brief(rows[chosen]),
                            "better_match": _brief(rows[best]), "cues": cues[best], "source": source,
                            "message": "The chosen row matches the request worse than another row. Re-check "
                                       "the request; keep the chosen ID only if it is right."}
                break
        return None


def _lists_of(result):
    for key, rows in _lists(result):
        yield key, rows
