"""Bounded sequential controller. Model backends receive detached messages only.

Deadlines are checked around blocking operations and passed to the backend. Hard
cancellation of a stalled backend is not provided by this synchronous controller.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time

from .actions import CallAction, FinishAction, parse_action
from .argument_policy import required_keys
from .contact_resolution import SEARCH, canonical_arguments, followup_arguments, needs_recovery, pick_contact
from .inputs import AgentRequest
from .guards import ActionGuard, GUARD_MODES
from .id_selection import IdSelector
from .exclusion_check import ExclusionChecker
from .prompts import build_messages, feedback_message, tool_message


def _copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


@dataclass(frozen=True)
class Limits:
    max_calls: int = 8
    max_attempts: int = 12
    max_new_tokens: int = 256
    seconds: float = 28.0

    def __post_init__(self):
        for name in ("max_calls", "max_attempts", "max_new_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seconds, bool) or not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("seconds must be positive and finite")


@dataclass
class ExecutionResult:
    submission: dict | None
    status: str
    termination_reason: str
    elapsed_seconds: float
    attempts: int
    trace: list[dict]
    limits: dict
    production_backend: bool
    error: dict | None = None


def run_sample(sample_id: str, request: AgentRequest, *, env_factory, backend,
               limits: Limits = Limits(), release: bool = True, clock=time.monotonic,
               protocol: str = "grounded", guard_mode: str = "off",
               demonstrations=None, absolute_deadline=None,
               argument_policy=None, clarification_policy=None,
               number_hints: bool = False, contact_canonical: bool = False,
               contact_recovery: bool = False, date_hints: bool = False,
               ask_when_ambiguous: bool = False, free_text_policy=None, id_cues=None,
               id_candidates: bool = False, id_lookup_policy=None, id_consistency: str = "off",
               exclusion_check: str = "off") -> ExecutionResult:
    """Call env_factory exactly once; export only that environment's actual state.

    env_factory is a zero-argument closure binding split/id/root. backend exposes
    generate(messages, max_new_tokens=..., deadline=...). Scripted backends must
    use release=False; production backends explicitly declare is_production=True.
    No retry follows an execution exception: a write may already have occurred.
    """
    production = getattr(backend, "is_production", False) is True
    if guard_mode not in GUARD_MODES:
        raise ValueError("unknown guard mode")
    if release and not production:
        raise ValueError("release inference requires a production backend")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be nonempty text")
    if absolute_deadline is not None and (type(absolute_deadline) not in (int, float) or not math.isfinite(absolute_deadline)):
        raise ValueError("absolute_deadline must be finite")
    started = clock()
    deadline = min(started + limits.seconds, absolute_deadline) if absolute_deadline is not None else started + limits.seconds
    trace, attempts, calls = [], 0, 0
    env, error, submission = None, None, None
    reason = "attempt_limit"
    messages = build_messages(request, protocol, demonstrations=demonstrations, number_hints=number_hints,
                              date_hints=date_hints, ask_when_ambiguous=ask_when_ambiguous)
    if hasattr(demonstrations, "select"):
        trace.append({"event": "demonstrations", "source_ids": list(demonstrations.select(request).source_ids)})
    if hasattr(backend, "begin_sample"):                 # prefix-cache backends: the initial messages are the shared prefix
        backend.begin_sample(len(messages))
    allowed = {tool["name"] for tool in request.tools}
    guard = ActionGuard(request) if guard_mode != "off" else None
    selector = (IdSelector(request, cues=id_cues, candidates=id_candidates, lookup_policy=id_lookup_policy,
                           consistency=id_consistency)
                if id_candidates or id_lookup_policy is not None or id_consistency != "off" else None)
    excluder = ExclusionChecker(request, mode=exclusion_check) if exclusion_check != "off" else None
    kinds = {tool.get("name"): tool.get("kind") for tool in request.tools}
    clarify = clarification_policy.session(request.request_text) if clarification_policy is not None else None
    try:
        env = env_factory()
        while attempts < limits.max_attempts:
            if clock() >= deadline:
                reason = "deadline"
                break
            if calls >= limits.max_calls:
                reason = "call_limit"
                break
            attempts += 1
            output = backend.generate(_copy(messages), max_new_tokens=limits.max_new_tokens,
                                      deadline=deadline)
            trace.append({"event": "generation", "attempt": attempts, "output": output})
            if clock() >= deadline:
                reason = "deadline"
                break
            try:
                action = parse_action(output)
            except ValueError as exc:
                feedback = {"error": str(exc)}
                trace.append({"event": "parse_error", **feedback})
                # Bad non-text backend outputs are not admitted into chat messages.
                if isinstance(output, str):
                    messages.append({"role": "assistant", "content": output})
                messages.append(feedback_message(feedback, protocol))
                continue
            messages.append({"role": "assistant", "content": output})
            if isinstance(action, FinishAction):
                reason = "finish"
                break
            if argument_policy is not None and action.name in allowed:
                reduced, dropped = argument_policy.apply(action.name, action.arguments,
                                                         required_keys(request.tools, action.name),
                                                         request.request_text)
                rules = argument_policy.fired(action.name, request.request_text)   # request-conditional rules (v2 files)
                if dropped:
                    # Keep the model's own action when the reduced one is not schema-valid.
                    applied = env.validate(action.name, _copy(reduced)).get("ok") is True
                    trace.append({"event": "argument_policy", "name": action.name,
                                  "dropped": dropped, "applied": applied, **({"rules": rules} if rules else {})})
                    if applied:
                        action = CallAction(action.name, reduced)
                elif rules:
                    trace.append({"event": "argument_policy", "name": action.name, "dropped": [], "applied": False,
                                  "rules": rules})
            if free_text_policy is not None and action.name in allowed:
                stripped, changed = free_text_policy.apply(action.name, action.arguments)
                if changed:
                    # Same rule as the argument policy: keep the model's action when the edited one is not schema-valid.
                    applied = env.validate(action.name, _copy(stripped)).get("ok") is True
                    trace.append({"event": "free_text_policy", "name": action.name, "changed": changed,
                                  "from": _copy(action.arguments), "to": _copy(stripped), "applied": applied})
                    if applied:
                        action = CallAction(action.name, stripped)
            if clarify is not None and action.name in allowed and "sys.ask_missing_info" in allowed:
                ask = clarify.check(action.name, action.arguments, kinds.get(action.name))
                if ask is not None and env.validate("sys.ask_missing_info", _copy(ask)).get("ok") is True:
                    trace.append({"event": "clarification_policy", "replaced": action.name,
                                  "arguments": _copy(action.arguments), "ask": _copy(ask)})
                    action = CallAction("sys.ask_missing_info", ask)
            validation = (env.validate(action.name, _copy(action.arguments))
                          if action.name in allowed else {"ok": False, "error": "tool unavailable"})
            trace.append({"event": "validation", "name": action.name, "result": _copy(validation)})
            if validation.get("ok") is not True:
                messages.append(feedback_message(validation, protocol))
                continue
            if guard is not None:
                decision = guard.check(action.name, action.arguments)
                trace.append({"event": "guard", "mode": guard_mode, "name": action.name,
                              "arguments": _copy(action.arguments), "result": _copy(decision)})
                if not decision["ok"] and guard_mode == "enforce":
                    messages.append(feedback_message(decision, protocol))
                    continue
            if selector is not None:
                lookups = selector.needs_lookup(action.name)
                if lookups:
                    # ID writes the pool always precedes with a list lookup: tell the model which read to call first.
                    feedback = {"error": "lookup_required", "tool": action.name, "lookup_tools": lookups,
                                "message": "Call one of lookup_tools first and take the ID from its result."}
                    trace.append({"event": "id_lookup", "name": action.name, "lookup_tools": lookups})
                    messages.append(feedback_message(feedback, protocol))
                    continue
                finding = selector.check(action.name, action.arguments)
                if finding is not None:
                    trace.append({"event": "id_consistency", "mode": id_consistency, "name": action.name, **finding})
                    if id_consistency == "feedback":
                        messages.append(feedback_message(finding, protocol))
                        continue
            if excluder is not None:
                finding = excluder.check(action.name, action.arguments)
                if finding is not None:
                    trace.append({"event": "exclusion_check", "mode": exclusion_check, "name": action.name,
                                  "arguments": _copy(action.arguments), **finding})
                    if exclusion_check == "block":
                        messages.append(feedback_message(finding, protocol))
                        continue
            if clock() >= deadline:
                reason = "deadline"
                break
            if contact_canonical:
                canonical = canonical_arguments(action.name, action.arguments)
                if canonical is not action.arguments and env.validate(action.name, _copy(canonical)).get("ok") is True:
                    trace.append({"event": "contact_canonical", "step": "capitalise",
                                  "from": _copy(action.arguments), "to": _copy(canonical)})
                    action = CallAction(action.name, canonical)
            calls += 1
            trace.append({"event": "call_started", "name": action.name,
                          "arguments": _copy(action.arguments)})
            result = env.call(action.name, _copy(action.arguments))
            trace.append({"event": "tool_result", "name": action.name, "result": _copy(result)})
            if guard is not None:
                guard.observe(action.name, action.arguments, result)
            if selector is not None:
                selector.observe(action.name, action.arguments, result)
            if excluder is not None:
                excluder.observe(action.name, action.arguments, result)
            if clarify is not None:
                clarify.observe(action.name, action.arguments, result)
            if clock() >= deadline:
                reason = "deadline"
                break
            if (contact_canonical or contact_recovery) and action.name == SEARCH:
                # Controller-issued reads (no state change); the model sees the last result instead of the first.
                def extra_search(arguments, step, observe_clarify=True):
                    nonlocal calls
                    if calls >= limits.max_calls or env.validate(SEARCH, _copy(arguments)).get("ok") is not True:
                        return None
                    calls += 1
                    trace.append({"event": "contact_canonical", "step": step, "to": _copy(arguments)})
                    trace.append({"event": "call_started", "name": SEARCH, "arguments": _copy(arguments)})
                    found = env.call(SEARCH, _copy(arguments))
                    trace.append({"event": "tool_result", "name": SEARCH, "result": _copy(found)})
                    if guard is not None:
                        guard.observe(SEARCH, arguments, found)
                    if selector is not None:
                        selector.observe(SEARCH, arguments, found)
                    if clarify is not None and observe_clarify:
                        clarify.observe(SEARCH, arguments, found)
                    return found
                followup = followup_arguments(SEARCH, action.arguments, result) if contact_canonical else None
                if followup is not None:
                    result = extra_search(followup, "research") or result
                elif (contact_recovery and needs_recovery(SEARCH, action.arguments, result)
                      and calls + 2 <= limits.max_calls):
                    # The full list is shown to the model if no name stands out, but it is not evidence of an
                    # ambiguous contact for the clarification policy.
                    listing = extra_search({}, "list", observe_clarify=False)
                    picked = pick_contact(action.arguments["query"], (listing or {}).get("contacts"))
                    if picked is not None and clock() < deadline:
                        result = extra_search({**action.arguments, "query": picked}, "recover") or listing
                    elif listing is not None:
                        result = listing
                if clock() >= deadline:
                    reason = "deadline"
                    break
            if action.name == "sys.ask_missing_info":
                reason = "clarification" if result.get("ok") is True else "clarification_rejected"
                break
            message = tool_message(action.name, result, protocol)
            hint = selector.hint(action.name, result) if selector is not None else None
            if hint:
                trace.append({"event": "id_hint", "name": action.name, "hint": hint})
                message["content"] += "\n" + hint
            messages.append(message)
    except TimeoutError as exc:
        reason = "deadline"
        error = {"type": type(exc).__name__, "message": str(exc)}
    except Exception as exc:
        reason = "execution_error"
        error = {"type": type(exc).__name__, "message": str(exc)}
    # Snapshot the one existing session even after a backend/call exception.
    if env is not None:
        try:
            submission = _copy({"id": sample_id, "tool_calls": env.get_tool_calls(),
                                "state_hash": env.get_state_hash()})
        except Exception as exc:
            reason = "snapshot_error"
            error = {"type": type(exc).__name__, "message": str(exc)}
    elapsed = clock() - started
    if clock() >= deadline and reason in ("finish", "clarification"):
        reason = "deadline"
    return ExecutionResult(submission, "completed" if reason in ("finish", "clarification") else "failed",
                           reason, elapsed, attempts, trace, asdict(limits), production, error)
