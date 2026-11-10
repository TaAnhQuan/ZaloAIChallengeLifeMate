"""Ask instead of guessing when a contact lookup is ambiguous.

Training-pool evidence (configs/clarification_policy_v1.json): after
`contacts.search` returns two or more contacts and not exactly one contact name
equals the query, gold asks with `sys.ask_missing_info` 56 times and acts once;
when exactly one name equals the query, gold acts 5 of 5 times.

At inference the controller reports each tool result to `observe` and each write
action to `check`. If the write uses an ambiguous contact (its id, email or phone
from that search), `check` returns the `sys.ask_missing_info` arguments to call
instead, naming the write tool and the argument that referenced the contact. No
labels are read here.

Optional `request_name_resolves` (v1.1, Nov 10): if the request text names exactly
one of the listed contacts (whole-word match), the search counts as resolved.
Training pool, ambiguous searches only: request names exactly one candidate ->
gold acts 9, asks 1; names two or more -> asks 59, acts 5.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unicodedata


POLICY_VERSION = 1


def _norm(value) -> str:
    return unicodedata.normalize("NFC", str(value)).casefold().strip()


def names_in_text(names, text) -> int:
    """Count the listed contacts (not distinct names) whose name occurs in text as whole words.

    Two contacts both named "Lan" count as two, so naming "Lan" stays ambiguous.
    """
    text = _norm(text or "")
    return sum(1 for n in map(_norm, names) if n and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text))


class ClarificationPolicy:
    def __init__(self, document: dict):
        if document.get("version") != POLICY_VERSION:
            raise ValueError("unsupported clarification policy version")
        rule = document.get("contact_ambiguity")
        if not isinstance(rule, dict) or not isinstance(rule.get("search_tool"), str):
            raise ValueError("clarification policy needs contact_ambiguity.search_tool")
        self.search_tool = rule["search_tool"]
        self.query_key = rule.get("query_key", "query")
        self.name_field = rule.get("name_field", "name")
        self.value_fields = tuple(rule.get("value_fields", ("id", "email", "phone")))
        self.request_name_resolves = rule.get("request_name_resolves", False) is True
        self.sha256 = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()

    @classmethod
    def load(cls, path) -> "ClarificationPolicy":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def session(self, request_text: str | None = None) -> "ClarificationSession":
        return ClarificationSession(self, request_text)


class ClarificationSession:
    """Per-sample state; create one per ToolEnv."""

    def __init__(self, policy: ClarificationPolicy, request_text: str | None = None):
        self.policy = policy
        self.request_text = request_text
        self.ambiguous: set[str] = set()

    def _values(self, contact) -> set[str]:
        return {str(contact[f]) for f in self.policy.value_fields
                if isinstance(contact, dict) and contact.get(f) not in (None, "")}

    def observe(self, name: str, arguments: dict, result) -> None:
        if name != self.policy.search_tool or not isinstance(result, dict) or result.get("ok") is not True:
            return
        contacts = next((v for v in result.values() if isinstance(v, list)), [])
        values = set().union(*(self._values(c) for c in contacts)) if contacts else set()
        query = arguments.get(self.policy.query_key) if isinstance(arguments, dict) else None
        exact = sum(_norm(c.get(self.policy.name_field)) == _norm(query)
                    for c in contacts if isinstance(c, dict)) if query else 0
        named = (names_in_text([c.get(self.policy.name_field) for c in contacts if isinstance(c, dict)],
                               self.request_text)
                 if self.policy.request_name_resolves else 0)
        if len(contacts) >= 2 and exact != 1 and named != 1:
            self.ambiguous |= values
        else:
            # A narrower or exact lookup resolves these contacts.
            self.ambiguous -= values

    def check(self, name: str, arguments: dict, kind: str | None):
        """Return sys.ask_missing_info arguments to use instead, or None."""
        if kind != "write" or not self.ambiguous or not isinstance(arguments, dict):
            return None
        for key, value in arguments.items():
            items = value if isinstance(value, list) else [value]
            if any(not isinstance(v, (dict, list)) and str(v) in self.ambiguous for v in items):
                return {"tool_name": name, "params": [key]}
        return None
