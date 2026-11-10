"""Prompt coverage upper bound (Phase 1, decides whether Phase 4 is worth doing).

For every request clip: which gold name/text slots (string tool arguments that occur in the transcript) and which
number/time spans also occur in text that a prompt would be allowed to contain? Allowed sources only:
  strict : user profile values, history assistant text, history assistant tool arguments and tool results
  +user  : strict plus the earlier user turns (gold text here; at test time these are ASR outputs, so this is an upper bound)
Contact lists and other app data live only in state.json, which is never used, so requests without history have almost
nothing to draw from. Gold labels are used only to count; nothing here feeds a model.
  python -m training_code.asr_round2.prompt_coverage --manifest .runtime/asr-finetune/data/validation.jsonl --name validation --output-json <f.json>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.asr_tools.asr_metrics import canonical_tokens, literal_slots, numeric_spans  # noqa: E402
from training_code.asr_round2.common import load_gold_records, read_jsonl, write_json  # noqa: E402


def _leaves(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _leaves(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _leaves(v)


def prompt_sources(record: dict) -> tuple[list[list[str]], list[list[str]]]:
    """(strict segments, user-turn segments) as lists of canonical tokens; each segment is matched on its own."""
    strict = [canonical_tokens(v) for v in _leaves(record.get("context", {}).get("user_profile", {}))]
    users = []
    for turn in record.get("history", []):
        if turn.get("role") == "assistant":
            strict.append(canonical_tokens(turn.get("text", "")))
            for call in turn.get("tool_calls", []) or []:
                strict += [canonical_tokens(v) for v in _leaves(call.get("arguments", {}))]
            strict += [canonical_tokens(v) for v in _leaves(turn.get("tool_results", []))]
        elif turn.get("role") == "user":
            users.append(canonical_tokens(turn.get("audio_text", "")))
    return [s for s in strict if s], [u for u in users if u]


def _contains(segments, tokens) -> bool:
    n = len(tokens)
    return any(seg[i:i + n] == tokens for seg in segments for i in range(len(seg) - n + 1))


def coverage(manifest_rows, records) -> dict:
    groups = {"no_history": [], "with_history": []}
    for row in manifest_rows:
        if row["kind"] != "request":
            continue
        record = records[row["id"]]
        strict, users = prompt_sources(record)
        slots = [s["tokens"] for s in literal_slots(row["text"], record["label"]["tool_calls"])]
        spans = numeric_spans(canonical_tokens(row["text"]))
        groups["with_history" if record.get("history") else "no_history"].append({
            "slots": len(slots), "slots_strict": sum(_contains(strict, s) for s in slots),
            "slots_plus_user": sum(_contains(strict + users, s) for s in slots),
            "spans": len(spans), "spans_strict": sum(_contains(strict, s) for s in spans),
            "spans_plus_user": sum(_contains(strict + users, s) for s in spans)})
    out = {}
    for name, items in list(groups.items()) + [("all", groups["no_history"] + groups["with_history"])]:
        t = {k: sum(i[k] for i in items) for k in ("slots", "slots_strict", "slots_plus_user", "spans", "spans_strict", "spans_plus_user")}
        out[name] = {"requests": len(items), **t}
    return out


def to_markdown(name: str, cov: dict) -> str:
    def rate(a, b):
        return "-" if not b else f"{100 * a / b:.1f}% ({a}/{b})"
    lines = [f"### Prompt coverage upper bound: {name}", "",
             "| Requests | n | Name/text slots in strict sources | + earlier user turns | Number/time spans in strict sources | + earlier user turns |",
             "|---|---:|---:|---:|---:|---:|"]
    for key in ("no_history", "with_history", "all"):
        c = cov[key]
        lines.append(f'| {key.replace("_", " ")} | {c["requests"]} | {rate(c["slots_strict"], c["slots"])} | '
                     f'{rate(c["slots_plus_user"], c["slots"])} | {rate(c["spans_strict"], c["spans"])} | '
                     f'{rate(c["spans_plus_user"], c["spans"])} |')
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    cov = coverage(read_jsonl(args.manifest), load_gold_records())
    cov["name"] = args.name
    write_json(args.output_json, cov)
    print(to_markdown(args.name, cov))


if __name__ == "__main__":
    main()
