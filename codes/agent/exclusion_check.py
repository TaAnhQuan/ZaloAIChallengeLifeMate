"""Deterministic exclusion check for requests with an exception clause (Q6, plans/agent/Q6_EXCLUSION_CHECK.md).

Many failures are one write too many: the request says "pay the bills except the ones over 500 thousand", "turn the lights off, but
leave the rooms whose air conditioner is on", "do not turn the fan on", and the model writes the excluded item although the tool
result it just read shows it is excluded. The rules below read the exception from the request text and evaluate it on the rows the
tools returned. Each rule is checked against the training pool's gold calls (`codes/evaluation/exclusion_check_eval.py`): it must
never block a gold call. Modes: off | audit (trace event only) | block (the proposed call is not executed; feedback to the model).
The controller never writes tool calls; it only refuses one, like ActionGuard.
"""
from __future__ import annotations

import re
import unicodedata

from .id_selection import _lists, fold

POLICY_VERSION = 1
MODES = ("off", "audit", "block")
MAX_BLOCKS = 2                      # blocks per sample; afterwards the model's call goes through (never loops)

EXCEPTION = ("tru", "rieng", "chua ra", "giu lai", "de do", "de lai", "cu de", "chua tra", "de nguyen", "giu nguyen",
             "khoi tra", "dung tra", "khong tra", "de do da")
ABOVE = re.compile(r"(?<!\w)(trên|hơn|quá|vượt)\s+", re.IGNORECASE)
BELOW = re.compile(r"(?<!\w)(dưới|ít hơn|thấp hơn)\s+", re.IGNORECASE)
WINDOW = 70                         # characters between the exception word and the threshold phrase

# device words -> (tool, device type, state that counts as "on")
DEVICES = {"quat": ("smart_home.fan_set", "fan", ("on",)), "den": ("smart_home.light_set", "light", ("on",)),
           "dieu hoa": ("smart_home.climate_set", "climate", ("cool", "heat", "dry", "fan", "auto", "on")),
           "may lanh": ("smart_home.climate_set", "climate", ("cool", "heat", "dry", "fan", "auto", "on"))}
NEGATION = r"(?:dung|khoi|khong can|khong|chua)(?: co)?(?: can)?"


def _first_number(text: str):
    from codes.vi_text.numbers_vi import parse_numbers
    for mention in parse_numbers(text):
        for candidate in mention.candidates:
            if candidate.kind in ("money", "cardinal") and isinstance(candidate.value, (int, float)):
                return candidate.value
    return None


def amount_exceptions(request_text: str):
    """[(op, limit)] for "except the ones over/under N" in the request: op is 'above' or 'below'."""
    lowered = unicodedata.normalize("NFC", request_text).lower()
    found = []
    for op, pattern in (("above", ABOVE), ("below", BELOW)):
        for match in pattern.finditer(lowered):
            limit = _first_number(lowered[match.end():match.end() + 40])
            if limit is None:
                continue
            around = fold(lowered[max(0, match.start() - WINDOW):match.end() + WINDOW])
            if any(re.search(rf"(?<!\w){cue}(?!\w)", around) for cue in EXCEPTION):
                found.append((op, limit))
    return found


def device_exceptions(request_text: str):
    """Room-condition exceptions: [(device word)] from "phòng nào (đang bật) <device> thì để nguyên / trừ"."""
    text = fold(unicodedata.normalize("NFC", request_text))
    out = []
    for word in DEVICES:
        if re.search(rf"(?<!\w)phong nao(?: dang)?(?: bat| mo)?(?: co)? {word}(?!\w)", text) and any(
                re.search(rf"(?<!\w){cue}(?!\w)", text) for cue in ("de nguyen", "giu nguyen", "tru", "de den", "dung tat", "khoi tat", "cu de")):
            out.append(word)
    return out


def negated_devices(request_text: str):
    """Tools the user said not to switch on: "quạt thì đừng bật", "đèn khỏi mở"."""
    text = fold(unicodedata.normalize("NFC", request_text))
    out = []
    for word, (tool, _, _) in DEVICES.items():
        if re.search(rf"(?<!\w){word}(?: thi)? {NEGATION} (?:bat|mo)(?!\w)", text):
            out.append(tool)
    return out


class ExclusionChecker:
    """One per sample, like ActionGuard / IdSelector."""

    def __init__(self, request, *, mode="off"):
        if mode not in MODES:
            raise ValueError("unknown exclusion check mode")
        self.mode = mode
        self.text = request.request_text
        self.tools = {tool["name"]: tool for tool in request.tools}
        self.amount = amount_exceptions(self.text)
        self.rooms = device_exceptions(self.text)
        self.negated = negated_devices(self.text)
        self.rows = {}                  # id -> row, from this run's list results (newest wins)
        self.blocks = 0

    def active(self) -> bool:
        return self.mode != "off" and bool(self.amount or self.rooms or self.negated)

    def observe(self, name, arguments, result, *, historical=False):
        if historical:
            return
        for _, rows in _lists(result):
            for row in rows:
                self.rows[row["id"]] = row

    def _devices(self):
        return [r for r in self.rows.values() if isinstance(r.get("state"), dict) and "type" in r]

    def _excluded_rooms(self, word):
        _, dtype, on_states = DEVICES[word]
        rooms = set()
        for row in self._devices():
            state = row["state"]
            if row.get("type") == dtype and (state.get("mode") in on_states or state.get("power") in on_states):
                rooms.add(row.get("room"))
        rooms.discard(None)
        return rooms

    def check(self, name, arguments):
        """Finding {"rule", "chosen", "reason", ...} when the proposed call writes something the request excluded, else None."""
        if not self.active() or self.blocks >= MAX_BLOCKS or self.tools.get(name, {}).get("kind") != "write":
            return None
        finding = None
        if name == "bill_payment.pay" and self.amount:
            row = self.rows.get(arguments.get("bill_id"))
            amount = row.get("amount") if row else None
            if isinstance(amount, (int, float)):
                for op, limit in self.amount:
                    if (op == "above" and amount > limit) or (op == "below" and amount < limit):
                        finding = {"rule": "amount_exception", "chosen": arguments["bill_id"],
                                   "reason": f"amount {amount} is {op} {limit}, which the request excluded"}
        if finding is None and name == "smart_home.light_set" and self.rooms and arguments.get("power") == "off":
            row = self.rows.get(arguments.get("device_id"))
            for word in self.rooms:
                if row and row.get("room") in self._excluded_rooms(word):
                    finding = {"rule": "room_exception", "chosen": arguments["device_id"],
                               "reason": f"room {row.get('room')} has {word} on, which the request said to leave alone"}
        if finding is None and name in self.negated:
            finding = {"rule": "negated_device", "chosen": arguments.get("device_id", ""),
                       "reason": "the request said not to switch this on, so no call to it is wanted"}
        if finding is None:
            return None
        if self.mode == "block":
            self.blocks += 1
        return {"error": "excluded_by_request", **finding,
                "message": "The request excluded this item. Do not call it; continue with the other items or finish."}
