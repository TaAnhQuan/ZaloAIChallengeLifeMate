"""Offline study (Phase E): are the speech-derived tool arguments recoverable from the ASR text, with and without the
new number and name modules? Train-split requests only; gold text and gold calls are used to score, never to infer.

NUMBER / TIME arguments: numeric leaves of the gold calls and the HH:MM of ISO datetimes. A target counts only if the
parser can derive it from the GOLD text (the parser ceiling). Then, on the ASR text:
  baseline  = digits, decimals, cardinals and plain "X giờ [Y]" times (what a careful reader gets without the module)
  module    = all readings (digit by digit, elisions, money, kém/rưỡi times, weekday ...)
  recoverable-any = some candidate equals the target;  top-1 = the best-ranked candidate of that mention equals it.
NAME arguments: the `query` of gold contacts.search calls. The ASR span aligned to the gold name is matched against the
contact names of that sample.  CANDIDATE LISTS COME FROM ToolEnv.get_state() ON THE TRAIN SPLIT (the organizer's tool
package, debugging use only), so this is an offline upper bound for a module that can see the contact list; at test time
the agent may only use names from tool results.
FALSE FIXES are measured on the gold text: the module changing a value the baseline already got right.
  python -m training_code.asr_round2.argument_recoverability --hyp <hyp.jsonl> --output-json <f.json> --output-md <f.md> [--thresholds t.json | --tune t.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.asr_tools.asr_metrics import alignment, canonical_text, canonical_tokens, literal_slots  # noqa: E402
from codes.vi_text import names_vi, numbers_vi  # noqa: E402
from training_code.asr_round2.common import DATA_ROOT, load_gold_records, read_hyp, write_json  # noqa: E402

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T(\d{2}):(\d{2})")
DEFAULT_THRESHOLDS = {"hi": 0.72, "lo": 0.5, "margin": 0.08}


# ------------------------------------------------------------------------------------------------ numbers
def numeric_targets(tool_calls) -> list[dict]:
    out = []

    def walk(value, key, tool):
        if isinstance(value, bool):
            return
        if isinstance(value, (int, float)):
            out.append({"kind": "number", "value": value, "key": f"{tool}.{key}"})
        elif isinstance(value, str) and (m := ISO.match(value)):
            out.append({"kind": "time", "value": f"{m[1]}:{m[2]}", "key": f"{tool}.{key}"})
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(v, k, tool)
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, key, tool)

    for call in tool_calls or []:
        walk(call.get("arguments", {}), "", call.get("name", ""))
    return out


def _equal(candidate, target) -> bool:
    if target["kind"] == "time":
        return candidate.kind == "time" and candidate.value == target["value"]
    return (candidate.kind in ("digits", "decimal", "cardinal", "digitwise", "elided", "money")
            and isinstance(candidate.value, (int, float)) and float(candidate.value) == float(target["value"]))


def baseline_view(mentions):
    """Mentions restricted to what a careful reader gets without the module."""
    out = []
    for m in mentions:
        plain_time = not any(w in m.text.split() for w in ("kém", "rưỡi"))
        keep = [c for c in m.candidates if c.kind in ("digits", "decimal", "cardinal") or (c.kind == "time" and plain_time)]
        if keep:
            out.append((m, keep))
    return out


def recoverable(views, target):
    """(any candidate equal, some mention's best candidate equal)."""
    any_hit = top_hit = False
    for _, cands in views:
        ranked = sorted(cands, key=lambda c: -c.confidence)
        if any(_equal(c, target) for c in cands):
            any_hit = True
        if ranked and _equal(ranked[0], target):
            top_hit = True
    return any_hit, top_hit


def number_study(rows, records) -> dict:
    counts = {k: 0 for k in ("targets", "ceiling", "base_any", "base_top", "mod_any", "mod_top",
                             "base_top_correct_on_gold", "false_fix_on_gold")}
    by_kind: dict[str, dict] = {}
    for row in rows:
        gold, hyp = row["ref"], row["hyp"]
        gold_mentions, hyp_mentions = numbers_vi.parse_numbers(gold), numbers_vi.parse_numbers(hyp)
        gold_full = [(m, m.candidates) for m in gold_mentions]
        gold_base, hyp_base, hyp_full = baseline_view(gold_mentions), baseline_view(hyp_mentions), [(m, m.candidates) for m in hyp_mentions]
        for target in numeric_targets(records[row["id"]]["label"]["tool_calls"]):
            if not recoverable(gold_full, target)[0]:
                continue                                    # not derivable from speech by the parser
            k = by_kind.setdefault(target["kind"], {c: 0 for c in counts})
            for bucket in (counts, k):
                bucket["targets"] += 1
                bucket["ceiling"] += 1
                b_any, b_top = recoverable(hyp_base, target)
                m_any, m_top = recoverable(hyp_full, target)
                bucket["base_any"] += b_any
                bucket["base_top"] += b_top
                bucket["mod_any"] += m_any
                bucket["mod_top"] += m_top
                g_base_top = recoverable(gold_base, target)[1]
                g_mod_top = recoverable(gold_full, target)[1]
                bucket["base_top_correct_on_gold"] += g_base_top
                bucket["false_fix_on_gold"] += g_base_top and not g_mod_top
    return {"all": counts, "by_kind": by_kind}


# ------------------------------------------------------------------------------------------------ names
def contact_names(sid: str, runtime) -> list[str]:
    env = runtime.ToolEnv("train", sid, root=DATA_ROOT)
    return [c["name"] for c in env.get_state().get("contacts", {}).get("contacts", [])]


def aligned_span(gold_text: str, slot_tokens: list[str], hyp_text: str) -> str:
    gold, hyp = canonical_tokens(gold_text), canonical_tokens(hyp_text)
    start = next((i for i in range(len(gold) - len(slot_tokens) + 1) if gold[i:i + len(slot_tokens)] == slot_tokens), -1)
    if start < 0:
        return ""
    wanted = range(start, start + len(slot_tokens))
    js, inside = [], False
    for op, i, j in alignment(gold, hyp):
        if i is not None and i in wanted:
            inside = i != wanted[-1]
            if j is not None:
                js.append(j)
        elif op == "ins" and inside:
            js.append(j)
    return " ".join(hyp[min(js):max(js) + 1]) if js else ""


def name_slots(rows, records, runtime) -> list[dict]:
    out = []
    for row in rows:
        calls = records[row["id"]]["label"]["tool_calls"]
        names = None
        for slot in literal_slots(row["ref"], calls):
            if (slot["tool"], slot["key"]) != ("contacts.search", "query"):
                continue
            if names is None:
                names = contact_names(row["id"], runtime)
            out.append({"id": row["id"], "gold": slot["value"], "gold_text": row["ref"], "tokens": slot["tokens"],
                        "span": aligned_span(row["ref"], slot["tokens"], row["hyp"]), "names": names})
    return out


def evaluate_names(slots, thresholds) -> dict:
    n = len(slots)
    c = {"slots": n, "gold_in_list": 0, "base_exact": 0, "mod_top_correct": 0, "use_top": 0, "use_top_correct": 0,
         "use_top_wrong": 0, "final_correct": 0, "gold_false_fix": 0, "gold_checked": 0}
    for s in slots:
        names = s["names"]
        in_list = any(canonical_text(x) == canonical_text(s["gold"]) for x in names)
        c["gold_in_list"] += in_list
        base = canonical_text(s["span"]) == canonical_text(s["gold"])
        c["base_exact"] += base
        res = names_vi.match_entity(s["span"], names, **thresholds)
        top_ok = bool(res.top) and canonical_text(res.top.candidate) == canonical_text(s["gold"])
        c["mod_top_correct"] += top_ok
        final = s["span"] if res.recommendation != "use_top" else res.top.candidate
        c["use_top"] += res.recommendation == "use_top"
        c["use_top_correct"] += res.recommendation == "use_top" and top_ok
        c["use_top_wrong"] += res.recommendation == "use_top" and not top_ok
        c["final_correct"] += canonical_text(final) == canonical_text(s["gold"])
        if in_list:                                             # false fixes: feed the GOLD name itself
            g = names_vi.match_entity(s["gold"], names, **thresholds)
            c["gold_checked"] += 1
            c["gold_false_fix"] += g.recommendation == "use_top" and canonical_text(g.top.candidate) != canonical_text(s["gold"])
    return c


def tune(slots) -> tuple[dict, list]:
    """Pick thresholds maximizing final-correct slots with no false fix on gold names (ties: fewer wrong fixes, higher hi)."""
    table = []
    for hi, lo, margin in itertools.product((0.6, 0.65, 0.7, 0.75, 0.8, 0.85), (0.4, 0.5, 0.6), (0.0, 0.05, 0.08, 0.12, 0.2)):
        if lo > hi:
            continue
        r = evaluate_names(slots, {"hi": hi, "lo": lo, "margin": margin})
        table.append(({"hi": hi, "lo": lo, "margin": margin}, r))
    ok = [t for t in table if t[1]["gold_false_fix"] == 0]
    best = max(ok or table, key=lambda t: (t[1]["final_correct"], -t[1]["use_top_wrong"], t[0]["hi"]))
    return best[0], table


# ------------------------------------------------------------------------------------------------ report
def pct(a, b):
    return "-" if not b else f"{100 * a / b:.1f}% ({a}/{b})"



def to_markdown(name, numbers, names, thresholds) -> str:
    n = numbers["all"]
    lines = [f"# Argument recoverability: {name}", "",
             "Gold text and gold calls are used for scoring only. Name candidates come from `ToolEnv.get_state()` on the train split (offline upper bound).", "",
             "## Number and time arguments (derivable from speech by the parser)", "",
             "| Kind | Targets | Baseline any | Baseline top-1 | Module any | Module top-1 | False fixes on gold text |", "|---|---:|---:|---:|---:|---:|---:|"]
    for label, c in [("all", n)] + sorted(numbers["by_kind"].items()):
        lines.append(f"| {label} | {c['targets']} | {pct(c['base_any'], c['targets'])} | {pct(c['base_top'], c['targets'])} | "
                     f"{pct(c['mod_any'], c['targets'])} | {pct(c['mod_top'], c['targets'])} | "
                     f"{pct(c['false_fix_on_gold'], c['base_top_correct_on_gold'])} |")
    lines += ["", f"## Contact names (`contacts.search.query`), thresholds {thresholds}", "",
              "| Slots | Gold name in the contact list | ASR span already exact | Module top-1 correct | Module says use_top | use_top correct | use_top wrong | Final correct (use_top replaces the span) | False fixes on gold names |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
              f"| {names['slots']} | {pct(names['gold_in_list'], names['slots'])} | {pct(names['base_exact'], names['slots'])} | "
              f"{pct(names['mod_top_correct'], names['slots'])} | {names['use_top']} | {names['use_top_correct']} | {names['use_top_wrong']} | "
              f"{pct(names['final_correct'], names['slots'])} | {pct(names['gold_false_fix'], names['gold_checked'])} |"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hyp", type=Path, required=True)
    parser.add_argument("--name", default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--thresholds", type=Path, help="JSON with hi, lo, margin (tuned on development data)")
    group.add_argument("--tune", type=Path, help="tune thresholds on THIS file and write them here (use cross-fit data only)")
    args = parser.parse_args(argv)
    from codes.agent.runtime import load_runtime
    records = load_gold_records()
    rows = [r for r in read_hyp(args.hyp) if r["kind"] == "request"]
    slots = name_slots(rows, records, load_runtime(DATA_ROOT, "train"))
    if args.tune:
        thresholds, _ = tune(slots)
        write_json(args.tune, thresholds)
    elif args.thresholds:
        thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    else:
        thresholds = DEFAULT_THRESHOLDS
    numbers, names = number_study(rows, records), evaluate_names(slots, thresholds)
    write_json(args.output_json, {"name": args.name or args.hyp.name, "thresholds": thresholds, "numbers": numbers, "names": names,
                                  "requests": len(rows)})
    text = to_markdown(args.name or args.hyp.name, numbers, names, thresholds)
    args.output_md.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
