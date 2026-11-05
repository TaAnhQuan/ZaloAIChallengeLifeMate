"""Build model-facing inputs without passing raw dataset records to a backend.

No filesystem access, tool execution, ASR, or transcript reference fallback.
Callers supply recognized text; provenance verification belongs to the adapter.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from collections.abc import Mapping


def _clone(value):
    """Detach JSON data so later tool/model mutations cannot change the source."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text")
    return value


@dataclass(frozen=True)
class AgentRequest:
    request_text: str
    context: dict
    history: tuple[dict, ...]
    tools: tuple[dict, ...]

    def to_payload(self) -> dict:
        """Detached structured input for a future prompt/chat-template builder."""
        return _clone({"request_text": self.request_text, "context": self.context,
                       "history": self.history, "tools": self.tools})


def select_tools(context: dict, catalog: dict) -> tuple[dict, ...]:
    """Select explicit installed tool names, plus the always-available ask tool.

    v3.2.0 catalogs use apps[].tools[]. Preserve full schemas and their custom
    constraints; reject ambiguous catalogs rather than guessing which to use.
    """
    installed = context.get("installed_apps")
    if not isinstance(installed, dict):
        raise ValueError("context.installed_apps must be an object")
    allowed = {"sys.ask_missing_info"}
    for app, entry in installed.items():
        names = entry.get("tools") if isinstance(entry, dict) else None
        if not isinstance(names, list) or any(
                not isinstance(name, str) or not name.startswith(app + ".") for name in names):
            raise ValueError(f"invalid installed tool list for {app}")
        allowed.update(names)
    tools = {}
    apps = catalog.get("apps")
    if not isinstance(apps, list):
        raise ValueError("expected catalog.apps list")
    for app in apps:
        entries = app.get("tools") if isinstance(app, dict) else None
        if not isinstance(entries, list):
            raise ValueError("catalog app must contain a tools list")
        for tool in entries:
            name = tool.get("name") if isinstance(tool, dict) else None
            if not isinstance(name, str) or not name:
                raise ValueError("catalog tool must have a name")
            if name in tools:
                raise ValueError(f"duplicate catalog tool: {name}")
            tools[name] = tool
    if "sys.ask_missing_info" not in tools:
        raise ValueError("catalog is missing sys.ask_missing_info")
    return tuple(_clone(tool) for name, tool in tools.items() if name in allowed)


def _context_view(context: dict) -> dict:
    result = {key: context[key] for key in ("current_time", "timezone") if key in context}
    for field, keys in (("location", ("lat", "lng")),
                        ("user_profile", ("name", "home_address", "work_address", "city"))):
        source = context.get(field)
        if source is not None:
            if not isinstance(source, dict):
                raise ValueError(f"context.{field} must be an object")
            result[field] = {key: source[key] for key in keys if key in source}
    return _clone(result)


def build_request(record: dict, *, request_text: str,
                  history_text: Mapping[int, str], catalog: dict) -> AgentRequest:
    """Build from recognized strings indexed by the ORIGINAL history positions.

    Extra/missing transcript indices fail explicitly. Assistant observations are
    supplied history, not instructions to replay. No environment is accepted.
    """
    context = record.get("context")
    turns = record.get("history")
    if not isinstance(context, dict) or not isinstance(turns, list):
        raise ValueError("record requires context object and history list")
    history, user_indices = [], set()
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            raise ValueError(f"history[{index}] must be an object")
        role = turn.get("role")
        item = {"role": role, "turn_index": index}
        if role == "user":
            user_indices.add(index)
            item["text"] = _text(history_text.get(index), f"history text at index {index}")
        elif role == "assistant":
            if "text" in turn:
                if not isinstance(turn["text"], str):
                    raise ValueError("assistant text must be a string")
                item["text"] = turn["text"]
            if "tool_calls" in turn:
                if not isinstance(turn["tool_calls"], list):
                    raise ValueError("historical tool_calls must be a list")
                calls = []
                for call in turn["tool_calls"]:
                    if (not isinstance(call, dict) or not isinstance(call.get("arguments"), dict)
                            or not isinstance(call.get("name"), str)):
                        raise ValueError("malformed historical tool call")
                    calls.append({"name": call["name"], "arguments": call["arguments"]})
                item["tool_calls"] = calls
            if "tool_results" in turn:
                if not isinstance(turn["tool_results"], list):
                    raise ValueError("historical tool_results must be a list")
                item["tool_results"] = turn["tool_results"]
        else:
            raise ValueError(f"unsupported historical role: {role!r}")
        history.append(_clone(item))
    if any(type(key) is not int for key in history_text) or set(history_text) != user_indices:
        raise ValueError("history transcript indices must exactly match user turn indices")
    return AgentRequest(_text(request_text, "request_text"), _context_view(context),
                        tuple(history), select_tools(context, catalog))


def build_train_diagnostic_request(record: dict, *, split: str, catalog: dict) -> AgentRequest:
    """Explicit gold-text adapter. Never call this from a release inference path."""
    if split != "train":
        raise ValueError("gold-text diagnostics are restricted to the train split")
    turns = record.get("history")
    if not isinstance(turns, list):
        raise ValueError("record requires a history list")
    return build_request(record, request_text=record.get("audio_text"),
                         history_text={i: turn.get("audio_text") for i, turn in enumerate(turns)
                                       if isinstance(turn, dict) and turn.get("role") == "user"},
                         catalog=catalog)
