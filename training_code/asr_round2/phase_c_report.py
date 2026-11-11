"""Phase C report: do the augmented models (small-aug, small-full-aug) beat small-run1 across clean + shifted hold-out audio?

Reads score JSONs (score_hyp.py output). Decision rule (as specified in the plan): prefer another model only if its
average normalized WER over clean + the 7 shifted sets is better by at least 1.0 point AND its clean normalized WER is
worse by at most 0.5 points. The 8-set average counts `mixed` (which reuses clips of the other sets); the average over
clean + the 6 independent conditions is reported next to it. Hold-out is the selection set here (see decision_log.md).
  python -m training_code.asr_round2.phase_c_report --output reports/asr/round2/phase-C.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import REPORTS, ROOT, read_json  # noqa: E402

CONDITIONS = ("noise15", "noise10", "reverb", "speed090", "speed110", "codec", "mixed")
INDEPENDENT = CONDITIONS[:-1]
P1 = REPORTS / "phase1_data"
PC = REPORTS / "round2" / "phaseC_data"


def load(model: str) -> dict:
    """norm WER / crit error / literal-exact / span rate for clean + each shifted set."""
    out = {}
    for name in ("clean",) + CONDITIONS:
        path = (P1 / ("score_holdout.json" if name == "clean" else f"score_holdout_shift_{name}.json")) if model == "small-run1" \
            else PC / f"score_{model}_{name}.json"
        s = read_json(path)["sets"]
        a, r = s["all"], s["request"]
        out[name] = {"norm_wer": a["norm_wer"], "raw_wer": a["raw_wer"], "crit_err": a["crit_err"],
                     "literal": r["literal_exact_rate"], "span": r["span_rate"]}
    return out


def avg(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def decide(base: dict, other: dict) -> dict:
    sets8 = ("clean",) + CONDITIONS
    sets7 = ("clean",) + INDEPENDENT
    gain8 = 100 * (avg(base[s]["norm_wer"] for s in sets8) - avg(other[s]["norm_wer"] for s in sets8))
    gain7 = 100 * (avg(base[s]["norm_wer"] for s in sets7) - avg(other[s]["norm_wer"] for s in sets7))
    clean_worse = 100 * (other["clean"]["norm_wer"] - base["clean"]["norm_wer"])
    return {"gain_8sets": gain8, "gain_clean_plus_6": gain7, "clean_worse_by": clean_worse,
            "adopt": gain8 >= 1.0 and clean_worse <= 0.5}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["small-run1", "small-aug", "small-full-aug"])
    args = parser.parse_args(argv)
    data = {m: load(m) for m in args.models}
    sets = ("clean",) + CONDITIONS
    lines = ["# Phase C: augmented models on clean and shifted hold-out audio", "",
             "Normalized WER, beam 5, 361 clips per set. The hold-out is the selection set for this phase.", "",
             "| Model | " + " | ".join(sets) + " | avg of 8 | avg clean+6 |", "|---|" + "---:|" * (len(sets) + 2)]
    for m, d in data.items():
        lines.append(f"| {m} | " + " | ".join(f"{100 * d[s]['norm_wer']:.2f}%" for s in sets) +
                     f" | {100 * avg(d[s]['norm_wer'] for s in sets):.2f}% | "
                     f"{100 * avg(d[s]['norm_wer'] for s in ('clean',) + INDEPENDENT):.2f}% |")
    lines += ["", "| Model | avg critical-token error | avg literal-slot exact (requests) | avg number/time spans |", "|---|---:|---:|---:|"]
    for m, d in data.items():
        lines.append(f"| {m} | {100 * avg(d[s]['crit_err'] for s in sets):.2f}% | {100 * avg(d[s]['literal'] for s in sets):.1f}% | "
                     f"{100 * avg(d[s]['span'] for s in sets):.1f}% |")
    lines += ["", "## Decision rule (better by >= 1.0 on the 8-set average and clean worse by <= 0.5)", "",
              "| Candidate | gain, 8 sets | gain, clean + 6 | clean worse by | adopt? |", "|---|---:|---:|---:|---|"]
    base = data["small-run1"]
    verdicts = {}
    for m in args.models:
        if m == "small-run1":
            continue
        v = verdicts[m] = decide(base, data[m])
        lines.append(f"| {m} | {v['gain_8sets']:+.2f} | {v['gain_clean_plus_6']:+.2f} | {v['clean_worse_by']:+.2f} | "
                     f"{'**yes**' if v['adopt'] else 'no'} |")
    lines += ["", "Differences under 0.5 WER points on 100 hold-out samples are within noise (interval about +/-2)."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return verdicts


if __name__ == "__main__":
    main()
