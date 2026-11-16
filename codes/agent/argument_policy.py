"""Drop optional arguments that the label convention almost never uses.

The policy file is built offline from training-pool gold calls only
(`codes/evaluation/argument_policy_build.py`); it lists, per tool, optional keys
that gold includes in under a fixed share of calls. At inference it never sees
labels: it removes those keys from a model action before validation, never a
required key, and the controller keeps the original action if the reduced one
fails the organizer's `env.validate`.

Version 2 documents (Q2, `configs/argument_policy_v3.json`) add two request-conditional rules, also derived from the
training pool only. `keep_if_request` keeps keys that the base list drops when the request text matches a pattern
(for example the date filter of `calendar.list_events` when the user asks about a day's schedule); `drop_if_request`
drops keys when it matches (for example the `contacts.search` query when the request is about e-mail). Patterns are
matched case-insensitively on the NFC-normalised request text. Version 1 documents behave exactly as before.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unicodedata


POLICY_VERSIONS = (1, 2)
POLICY_VERSION = 1


def _conditional(document, field):
    rules = document.get(field, {})
    if not isinstance(rules, dict):
        raise ValueError(f"argument policy '{field}' must map tool names to rules")
    out = {}
    for name, rule in rules.items():
        keys, pattern = (rule.get("keys"), rule.get("pattern")) if isinstance(rule, dict) else (None, None)
        if not (isinstance(name, str) and isinstance(keys, list) and keys and all(isinstance(k, str) for k in keys)
                and isinstance(pattern, str)):
            raise ValueError(f"argument policy '{field}' rules need a key list and a pattern")
        out[name] = (frozenset(keys), re.compile(pattern, re.IGNORECASE))
    return out


class ArgumentPolicy:
    def __init__(self, document: dict):
        version = document.get("version")
        if version not in POLICY_VERSIONS:
            raise ValueError("unsupported argument policy version")
        drops = document.get("drop")
        if not isinstance(drops, dict) or not all(
                isinstance(k, str) and isinstance(v, list) and all(isinstance(x, str) for x in v)
                for k, v in drops.items()):
            raise ValueError("argument policy 'drop' must map tool names to key lists")
        self.drop = {name: frozenset(keys) for name, keys in drops.items()}
        if version == 1 and any(f in document for f in ("keep_if_request", "drop_if_request")):
            raise ValueError("conditional rules need argument policy version 2")
        self.keep_if = _conditional(document, "keep_if_request")
        self.drop_if = _conditional(document, "drop_if_request")
        self.sha256 = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()

    @classmethod
    def load(cls, path) -> "ArgumentPolicy":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def _keys(self, name: str, request_text: str):
        """(keys to drop, names of the conditional rules that matched) for this tool and request."""
        keys = set(self.drop.get(name, ()))
        fired = []
        text = unicodedata.normalize("NFC", request_text or "")
        keep = self.keep_if.get(name)
        if keep and keep[1].search(text):
            keys -= keep[0]
            fired.append("keep_if_request")
        drop = self.drop_if.get(name)
        if drop and drop[1].search(text):
            keys |= drop[0]
            fired.append("drop_if_request")
        return keys, fired

    def apply(self, name: str, arguments: dict, required=(), request_text: str = "") -> tuple[dict, list[str]]:
        """Return (reduced arguments, dropped keys); required keys are never dropped."""
        if not isinstance(arguments, dict):
            return arguments, []
        keys, _ = self._keys(name, request_text)
        if not keys:
            return arguments, []
        protected = set(required)
        dropped = sorted(k for k in arguments if k in keys and k not in protected)
        if not dropped:
            return arguments, []
        return {k: v for k, v in arguments.items() if k not in dropped}, dropped

    def fired(self, name: str, request_text: str = "") -> list[str]:
        """Names of the request-conditional rules that match (for the trace); empty for version 1 policies."""
        return self._keys(name, request_text)[1]


def required_keys(tools, name) -> tuple[str, ...]:
    for tool in tools:
        if tool.get("name") == name:
            return tuple(tool.get("parameters", {}).get("required", ()))
    return ()
