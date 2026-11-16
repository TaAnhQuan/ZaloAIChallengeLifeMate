"""Strip leading command stems from short free-text arguments (Q3, plans/agent/Q3_FREE_TEXT.md).

The label convention keeps only the task phrase in `reminders.create.content` and `tasks.add.title` ("uống thuốc theo
đơn", "Kiểm tra cuộn ruy băng"); it never starts the value with the command that asked for it ("nhắc tôi ...",
"thêm việc ..."). Training pool, 121 gold values of these two keys: 0 start with nhắc/nhớ/thêm/tạo/ghi/đặt, and the
rule leaves all 121 unchanged (no false fixes). The model sometimes copies the command into the value.

Only a leading stem is removed, only for the keys listed in the policy file, and the controller keeps the model's
own action when the reduced one fails the organizer's `env.validate` (same pattern as the argument policy).
No tunable threshold: nothing here was fitted on validation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unicodedata

POLICY_VERSION = 1
_PRONOUN = r"(?:tôi|anh|chị|em|mình|bố|ba|mẹ|má|con)"
_STEM = re.compile(
    r"^\s*(?:"
    r"(?:nhắc|nhớ)\s+(?:" + _PRONOUN + r"\s+)?(?:(?:là|phải|việc)\s+)?"
    r"|(?:thêm|tạo)\s+(?:việc|công việc|task|nhiệm vụ)\s+(?:(?:là|mới)\s+)?"
    r")", re.IGNORECASE)


def strip_command_stem(value: str) -> str:
    """Remove one leading command stem; the value is returned unchanged if nothing (or everything) would be left."""
    text = unicodedata.normalize("NFC", value)
    reduced = _STEM.sub("", text, count=1)
    rest = reduced.strip()
    if reduced == text or not rest or re.fullmatch(_PRONOUN, rest, re.IGNORECASE):
        return value                       # no stem, or only an address pronoun would remain
    return rest


class FreeTextPolicy:
    def __init__(self, document: dict):
        if document.get("version") != POLICY_VERSION:
            raise ValueError("unsupported free-text policy version")
        keys = document.get("strip_command_stem")
        if not isinstance(keys, dict) or not all(
                isinstance(k, str) and isinstance(v, list) and all(isinstance(x, str) for x in v)
                for k, v in keys.items()):
            raise ValueError("free-text policy 'strip_command_stem' must map tool names to key lists")
        self.keys = {name: tuple(values) for name, values in keys.items()}
        self.sha256 = hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()

    @classmethod
    def load(cls, path) -> "FreeTextPolicy":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def apply(self, name: str, arguments: dict) -> tuple[dict, list[str]]:
        """Return (arguments with stems removed, changed keys). The input is never modified."""
        keys = self.keys.get(name)
        if not keys or not isinstance(arguments, dict):
            return arguments, []
        changed, result = [], dict(arguments)
        for key in keys:
            value = arguments.get(key)
            if isinstance(value, str):
                reduced = strip_command_stem(value)
                if reduced != value:
                    result[key] = reduced
                    changed.append(key)
        return (result, changed) if changed else (arguments, [])
