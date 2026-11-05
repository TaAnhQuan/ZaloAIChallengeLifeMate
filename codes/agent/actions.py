"""Strict next-action protocol shared by model backends and the controller."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class CallAction:
    name: str
    arguments: dict


@dataclass(frozen=True)
class FinishAction:
    pass


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON number exceeds finite float range")
    return number


def parse_action(text: str) -> CallAction | FinishAction:
    """Accept exactly one complete JSON action, never prose/fences/partial output.

    Tool availability and argument schemas are checked by the controller using
    the organizer runtime, not by this syntax parser.
    """
    if not isinstance(text, str):
        raise ValueError("action output must be text")
    try:
        value = json.loads(text, object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant, parse_float=_finite_float)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"invalid action JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("action must be an object")
    if value == {"action": "finish"}:
        return FinishAction()
    if set(value) != {"action", "name", "arguments"} or value.get("action") != "call":
        raise ValueError("expected a call action or a finish action with no extra fields")
    if not isinstance(value["name"], str) or not value["name"].strip():
        raise ValueError("call name must be a nonempty string")
    if not isinstance(value["arguments"], dict):
        raise ValueError("call arguments must be an object")
    return CallAction(value["name"], value["arguments"])
