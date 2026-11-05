"""Local approximation of LifeMate call matching; not the organizer executable.

Published: exact tool/non-fuzzy arguments, lowercase/NFC fuzzy token-F1 > .6,
one-to-one matching ignoring call order. Local assumptions: whitespace token
multisets, punctuation retained, exact argument-key presence, ordered arrays,
and strict JSON scalar types (including int versus float). No inference imports.
"""
from __future__ import annotations

from collections import Counter
import unicodedata


METRIC_VERSION = "lifemate-local-approx-v1"


def tokens(text):
    return unicodedata.normalize("NFC", text.lower()).split()


def token_f1(left, right):
    a, b = tokens(left), tokens(right)
    if not a or not b:
        return float(not a and not b)
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2 * overlap / (len(a) + len(b))


def fuzzy_equal(left, right):
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    a, b = tokens(left), tokens(right)
    if not a or not b:
        return not a and not b
    overlap = sum((Counter(a) & Counter(b)).values())
    # Exact rational comparison: F1 must be STRICTLY greater than 3/5.
    return 10 * overlap > 3 * (len(a) + len(b))


def value_equal(left, right, schema=None, *, fuzzy=True):
    schema = schema or {}
    if fuzzy and schema.get("x-match") == "fuzzy":
        return fuzzy_equal(left, right)
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(value_equal(
            left[k], right[k], schema.get("properties", {}).get(k, {}), fuzzy=fuzzy) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(value_equal(a, b, schema.get("items", {}), fuzzy=fuzzy)
                                             for a, b in zip(left, right))
    return left == right


def catalog_tools(catalog):
    tools = {}
    for app in catalog["apps"]:
        for tool in app["tools"]:
            name = tool["name"]
            if name in tools:
                raise ValueError(f"duplicate catalog tool: {name}")
            tools[name] = tool
    return tools


def calls_equal(predicted, gold, tools, *, fuzzy=True):
    name = gold["name"]
    if predicted["name"] != name or name not in tools:
        return False
    return value_equal(predicted["arguments"], gold["arguments"], tools[name].get("parameters", {}), fuzzy=fuzzy)


def maximum_matching(edges, n_gold):
    """Deterministic augmenting paths, returning (prediction, gold) index pairs."""
    if type(n_gold) is not int or n_gold < 0 or any(
            type(g) is not int or not 0 <= g < n_gold for adjacent in edges for g in adjacent):
        raise ValueError("invalid bipartite graph")
    owners = {}

    def augment(predicted, seen):
        for gold in edges[predicted]:
            if gold in seen:
                continue
            seen.add(gold)
            if gold not in owners or augment(owners[gold], seen):
                owners[gold] = predicted
                return True
        return False

    for predicted in range(len(edges)):
        augment(predicted, set())
    return sorted((predicted, gold) for gold, predicted in owners.items())


def match_calls(predicted, gold, tools, *, fuzzy=True):
    edges = [[j for j, target in enumerate(gold) if calls_equal(call, target, tools, fuzzy=fuzzy)]
             for call in predicted]
    return maximum_matching(edges, len(gold))


def score_sample(prediction, gold_calls, expected_hash, tools):
    for call in gold_calls:
        if call["name"] not in tools:
            raise ValueError(f"unknown gold tool: {call['name']}")
    predicted = prediction["tool_calls"]
    pairs = match_calls(predicted, gold_calls, tools)
    exact = match_calls(predicted, gold_calls, tools, fuzzy=False)
    denominator = len(predicted) + len(gold_calls)
    f1 = 2 * len(pairs) / denominator if denominator else 1.0
    exact_f1 = 2 * len(exact) / denominator if denominator else 1.0
    state = prediction["state_hash"] == expected_hash
    return {"id": prediction["id"], "state_match": state,
            "call_f1": f1, "sample_score": f1 if state else 0.0,
            "strict_call_f1": exact_f1,
            "strict_calls_and_state": state and len(exact) == len(predicted) == len(gold_calls),
            "n_predicted": len(predicted), "n_gold": len(gold_calls), "n_matched": len(pairs),
            "matched_pairs": pairs,
            "unmatched_prediction_indices": [i for i in range(len(predicted)) if all(i != p for p, _ in pairs)],
            "unmatched_gold_indices": [i for i in range(len(gold_calls)) if all(i != g for _, g in pairs)]}
