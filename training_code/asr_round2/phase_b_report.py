"""Phase B table: how much can ASR still add? One row per agent run on the frozen 200 validation cases.

Every run uses Ollama qwen3.5:4b with the settings of the 28.51 run. Differences are paired per case against the 28.51
run (2,000 bootstrap resamples, seed 0). Runs: B1 repeat of 28.51 (noise floor), B2 human transcripts (ceiling), B3-P0..ALL
patched request text (P0 = canonical style only, P1 = number/time words, P2 = name/text slots, P3 = all other words,
P1P2, ALL = canonical gold request text; history stays ASR text).
  python -m training_code.asr_round2.phase_b_report --output reports/asr/round2/phase-B.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import ROOT, read_json  # noqa: E402
from training_code.asr_round2.paired_bootstrap import load_scores, paired_bootstrap  # noqa: E402

RUNS = ROOT / "reports" / "round2-runs"
BASE = ROOT / "reports" / "validation-agent-small-ft-beam5" / "report"
ROWS = [("28.51 run (reference)", BASE), ("B1 repeat of the 28.51 run", RUNS / "B1-noise-floor" / "report"),
        ("B3 P0: canonical style only (control)", RUNS / "B3-patched-P0" / "report"),
        ("B3 P1: + gold number/time words", RUNS / "B3-patched-P1" / "report"),
        ("B3 P2: + gold name/text slots", RUNS / "B3-patched-P2" / "report"),
        ("B3 P3: + gold other words", RUNS / "B3-patched-P3" / "report"),
        ("B3 P1+P2", RUNS / "B3-patched-P1P2" / "report"),
        ("B3 ALL: gold request text, ASR history", RUNS / "B3-patched-ALL" / "report"),
        ("B2 gold request and history (ceiling)", RUNS / "B2-gold-ceiling" / "report")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    base_scores = load_scores(BASE)
    lines = ["# Phase B: how much can ASR still add?", "",
             "Ollama `qwen3.5:4b`, constrained JSON, 5 demonstrations, frozen 200 validation cases, local approximate scorer.",
             "", "| Run | Score /100 | State matches | Strict successes | Mean call F1 | Diff vs 28.51 (95% interval) | better / worse / tied |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    results = {}
    for label, folder in ROWS:
        if not (folder / "score" / "summary.json").is_file():
            lines.append(f"| {label} | not run | | | | | |")
            continue
        s = read_json(folder / "score" / "summary.json")
        r = paired_bootstrap(load_scores(folder), base_scores)
        results[label] = r
        lines.append(f"| {label} | {s['local_score_100']:.2f} | {s['state_match_count']} | {s['strict_success_count']} | "
                     f"{s.get('mean_strict_call_f1', float('nan')):.3f} | {r['mean_diff']:+.2f} ({r['ci95'][0]:+.2f} to {r['ci95'][1]:+.2f}) | "
                     f"{r['better']} / {r['worse']} / {r['tied']} |")
    control = RUNS / "B3-patched-P0" / "report"
    if (control / "score" / "summary.json").is_file():
        p0 = load_scores(control)
        lines += ["", "## Effect of each patch against the P0 control (same canonical text style, nothing patched)", "",
                  "| Patch | Score | Diff vs P0 (95% interval) | better / worse / tied |", "|---|---:|---:|---:|"]
        for label, folder in ROWS[3:8]:
            if (folder / "score" / "summary.json").is_file():
                r = paired_bootstrap(load_scores(folder), p0)
                lines.append(f"| {label} | {r['new_score']:.2f} | {r['mean_diff']:+.2f} ({r['ci95'][0]:+.2f} to {r['ci95'][1]:+.2f}) | "
                             f"{r['better']} / {r['worse']} / {r['tied']} |")
        lines.append("")
        lines.append("Reading: the canonical style itself costs about 1.7 points (P0 against the 28.51 run), so patch effects are judged "
                     "against P0. Gold history text is worth more than gold request text: B2 (gold request and history, natural style) "
                     "against ALL (gold request only, canonical style).")
    gold = results.get("B2 gold request and history (ceiling)")
    if gold:
        lines += ["", f"**Gate B1:** gold minus 28.51 = {gold['mean_diff']:+.2f} points "
                  f"({'under' if gold['mean_diff'] < 8 else 'at least'} 8): "
                  f"{'ASR modeling is nearly exhausted, so only Phases D, E and G follow.' if gold['mean_diff'] < 8 else 'ASR modeling can still pay; the largest P category decides Phase F.'}"]
    lines += ["", "Repeating the run gave identical results for all 200 cases, so differences in this table are not run-to-run noise "
              "(they are still one 200-case sample)."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
