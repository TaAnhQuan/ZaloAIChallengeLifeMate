"""Drop optional arguments that the label convention almost never uses.

The policy file is built offline from training-pool gold calls only
(`codes/evaluation/argument_policy_build.py`); it lists, per tool, optional keys
that gold includes in under a fixed share of calls. At inference it never sees
labels: it removes those keys from a model action before validation, never a
required key, and the controller keeps the original action if the reduced one
fails the organizer's `env.validate`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


POLICY_VERSION = 1


class ArgumentPolicy:
    def __init__(self, document: dict):
        if document.get("version") != POLICY_VERSION:
            raise ValueError("unsupported argument policy version")
        drops = document.get("drop")
        if not isinstance(drops, dict) or not all(
                isinstance(k, str) and isinstance(v, list) and all(isinstance(x, str) for x in v)
                for k, v in drops.items()):
            raise ValueError("argument policy 'drop' must map tool names to key lists")
        self.drop = {name: frozenset(keys) for name, keys in drops.items()}
        self.sha256 = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()

    @classmethod
    def load(cls, path) -> "ArgumentPolicy":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def apply(self, name: str, arguments: dict, required=()) -> tuple[dict, list[str]]:
        """Return (reduced arguments, dropped keys); required keys are never dropped."""
        keys = self.drop.get(name)
        if not keys or not isinstance(arguments, dict):
            return arguments, []
        protected = set(required)
        dropped = sorted(k for k in arguments if k in keys and k not in protected)
        if not dropped:
            return arguments, []
        return {k: v for k, v in arguments.items() if k not in dropped}, dropped


def required_keys(tools, name) -> tuple[str, ...]:
    for tool in tools:
        if tool.get("name") == name:
            return tuple(tool.get("parameters", {}).get("required", ()))
    return ()
