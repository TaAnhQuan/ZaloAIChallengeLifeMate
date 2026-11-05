"""Reference provenance and stalled-write checks using supplied observations only.

No state-file reads, label access, tool execution, or entity-name-to-ID guessing.
Reference provenance establishes where a value came from, not current existence
or whether it is the right entity for the user's intent.
"""
from __future__ import annotations

from collections import defaultdict
import json
import re


GUARD_MODES = ("off", "audit", "enforce")


def reference_values(schema, value, path=""):
    """Walk actual supplied arguments, including nested objects and arrays."""
    if isinstance(schema.get("x-ref"), str):
        yield path, schema["x-ref"], value
    if isinstance(value, dict):
        for key, item in value.items():
            child = schema.get("properties", {}).get(key)
            if child:
                yield from reference_values(child, item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from reference_values(schema.get("items", {}), item, f"{path}[{index}]")


def _reference_fields(schema):
    for key, child in schema.get("properties", {}).items():
        if isinstance(child.get("x-ref"), str):
            yield child["x-ref"], key
        yield from _reference_fields(child)
    if isinstance(schema.get("items"), dict):
        yield from _reference_fields(schema["items"])


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _singular(value):
    if value.endswith("ies"):
        return value[:-3] + "y"
    return value[:-1] if value.endswith("s") else value


class ActionGuard:
    def __init__(self, request):
        self.tools = {tool["name"]: tool for tool in request.tools}
        self.fields = defaultdict(set)
        self.aliases = defaultdict(set)
        self.known = defaultdict(set)
        self.observations = defaultdict(set)
        self.failed_writes = {}
        texts = [request.request_text]
        for tool in request.tools:
            for namespace, field in _reference_fields(tool.get("parameters", {})):
                self.fields[namespace].add(field)
                collection = namespace.rsplit(".", 1)[-1]
                self.aliases[namespace].update((collection, _singular(collection)))
                if field.endswith("_id"):
                    self.aliases[namespace].add(field[:-3])
        for turn in request.history:
            if isinstance(turn.get("text"), str):
                texts.append(turn["text"])
            if turn["role"] == "assistant":
                calls, results = turn.get("tool_calls", []), turn.get("tool_results", [])
                for call, result in zip(calls, results):
                    # Historical calls are observed, never executed or added to
                    # this attempt's stalled-write cache.
                    self.observe(call["name"], call["arguments"], result, historical=True)
        self.texts = "\n".join(texts)

    def _user_literal(self, value):
        # A person's name in prose is not evidence for a contact_id. Permit
        # opaque identifier-shaped literals, or an explicitly introduced ID.
        shaped = "_" in value or (any(c.isalpha() for c in value) and any(c.isdigit() for c in value))
        escaped = re.escape(value)
        if shaped and re.search(r"(?<!\w)" + escaped + r"(?!\w)", self.texts):
            return True
        return bool(re.search(r"\b(?:id|mã)\s*[:=]?\s*[\"']?" + escaped + r"(?!\w)", self.texts, re.I))

    def _collect(self, namespace, value, inside=False, *, foreign=False):
        aliases, fields = self.aliases[namespace], self.fields[namespace]
        if foreign:
            # Generic names such as items/item_id can denote different apps.
            # Cross-app evidence must have an unambiguous namespace label.
            aliases = {a for a in aliases if sum(a in s for s in self.aliases.values()) == 1}
            fields = {f for f in fields if sum(f in s for s in self.fields.values()) == 1}
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, str) and (key in fields or (inside and key == "id")):
                    self.known[namespace].add(item)
                if inside and isinstance(item, dict) and key not in fields and key not in aliases:
                    # Some catalogs return a collection keyed by resource ID.
                    if "id" not in value and "id" not in item and ("_" in key or any(c.isdigit() for c in key)):
                        self.known[namespace].add(key)
                if key in aliases and isinstance(item, list):
                    self.known[namespace].update(v for v in item if isinstance(v, str))
                self._collect(namespace, item, key in aliases, foreign=foreign)
        elif isinstance(value, list):
            for item in value:
                self._collect(namespace, item, inside, foreign=foreign)

    def _fingerprint(self, name, arguments):
        app = name.split(".", 1)[0]
        apps = {app} | {ref.split(".", 1)[0] for _, ref, _ in reference_values(
            self.tools.get(name, {}).get("parameters", {}), arguments)}
        return tuple((app, len(self.observations[app])) for app in sorted(apps))

    def _lookup_tools(self, namespace):
        app = namespace.split(".", 1)[0]
        candidates = []
        for name, tool in self.tools.items():
            if name.split(".", 1)[0] != app or tool.get("kind") != "read":
                continue
            schema = tool.get("parameters", {})
            if any(schema.get("properties", {}).get(key, {}).get("x-ref") for key in schema.get("required", [])):
                continue
            returns = tool.get("returns", "")
            matched = any(re.search(r"\b" + re.escape(alias) + r"\b", returns) for alias in self.aliases[namespace])
            candidates.append((not matched, name))
        return [name for _, name in sorted(candidates)[:6]]

    def check(self, name, arguments):
        spec = self.tools.get(name, {})
        issues = []
        for path, namespace, value in reference_values(spec.get("parameters", {}), arguments):
            if not isinstance(value, str) or (value not in self.known[namespace] and not self._user_literal(value)):
                issues.append({"error": "reference_not_observed", "path": path,
                               "reference": namespace, "value": value,
                               "known_values": sorted(self.known[namespace])[:12],
                               "lookup_tools": self._lookup_tools(namespace)})
        key = _canonical({"name": name, "arguments": arguments})
        if spec.get("kind") == "write" and self.failed_writes.get(key) == self._fingerprint(name, arguments):
            issues.append({"error": "stalled_write_retry", "message": (
                "This identical write already failed. Obtain new relevant information, "
                "correct the arguments, ask for missing information, or finish; do not repeat it.")})
        return {"ok": not issues, "issues": issues}

    def observe(self, name, arguments, result, *, historical=False):
        if not isinstance(result, dict):
            return
        app = name.split(".", 1)[0]
        self.observations[app].add(_canonical(result))
        if result.get("ok") is True:
            for namespace in self.fields:
                # Explicit contact_id and nested contact.id are valid evidence
                # even when returned by SMS/phone rather than contacts.search.
                self._collect(namespace, result, foreign=namespace.split(".", 1)[0] != app)
            spec = self.tools.get(name, {})
            if spec.get("kind") == "write" and result.get("done") is not False:
                own = [ns for ns in self.fields if ns.split(".", 1)[0] == app]
                if len(own) == 1:
                    # Unambiguous single-resource app creation envelopes.
                    for item in (result, result.get("item", {})):
                        if isinstance(item, dict) and isinstance(item.get("id"), str):
                            self.known[own[0]].add(item["id"])
                # A successful supplied write is evidence for its used refs.
                for _, namespace, value in reference_values(spec.get("parameters", {}), arguments):
                    if isinstance(value, str):
                        self.known[namespace].add(value)
        if not historical and self.tools.get(name, {}).get("kind") == "write":
            key = _canonical({"name": name, "arguments": arguments})
            if result.get("ok") is not True or result.get("done") is False:
                self.failed_writes[key] = self._fingerprint(name, arguments)
            else:
                self.failed_writes.pop(key, None)
