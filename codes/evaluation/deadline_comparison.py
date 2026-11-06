"""Compare raw-audio development controls/candidates and observed timing gates.

Reads actual saved exports; invokes the pure train scorer, never ToolEnv/model
inference. Timing-gated values are local diagnostics, not organizer A30 scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from codes.agent.audio_inputs import sha
from codes.agent.predict import validate_timed_rows
from .score import main as score_main, read_jsonl, strict_json


ROOT = Path(__file__).resolve().parents[2]


def timed_metrics(scores, timed_rows):
    by_id = {r["id"]: r for r in timed_rows}
    validate_timed_rows(timed_rows, [s["id"] for s in scores])
    times = [by_id[s["id"]]["time"] / 1000 for s in scores]
    ordered = sorted(times)
    return {"n_samples": len(scores), "local_score_100": 100 * statistics.mean(s["sample_score"] for s in scores),
        "observed_timing_gated_score_100": 100 * statistics.mean(
            s["sample_score"] if t <= 30 else 0 for s, t in zip(scores, times)),
        "strict_success_count": sum(s["strict_calls_and_state"] for s in scores),
        "strict_success_within_30s": sum(s["strict_calls_and_state"] and t <= 30 for s, t in zip(scores, times)),
        "within_30s": sum(t <= 30 for t in times), "median_seconds": statistics.median(times),
        "p95_seconds": ordered[min(len(ordered) - 1, int(len(ordered) * .95))], "max_seconds": max(times)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or output.is_relative_to(ROOT / "data"):
        parser.error("choose a fresh comparison directory outside organizer data")
    manifests = [strict_json((p / "manifest.json").read_text()) for p in (args.before, args.after)]
    a, b = manifests
    keys = ("split", "ids", "dataset_sha256", "catalog_sha256", "suite_sha256", "budget", "limits",
            "guard_mode", "demonstrations_sha256", "source_sha256", "asr_library_sha256", "asr")
    if any(a.get(k) != b.get(k) for k in keys) or a["split"] != "train":
        raise ValueError("comparison inputs/settings/source differ")
    if (a["budget_mode"], b["budget_mode"]) != ("legacy", "sample"):
        raise ValueError("expected legacy control and shared-sample candidate")
    agent_a, agent_b = (dict(m["agent"]) for m in manifests)
    agent_a.pop("load_seconds", None)
    agent_b.pop("load_seconds", None)
    if agent_a != agent_b:
        raise ValueError("agent model/decoding/hardware differ")
    checkpoints = [read_jsonl(p / "checkpoint.jsonl") for p in (args.before, args.after)]
    if any([r["result"]["submission"]["id"] for r in rows] != a["ids"] for rows in checkpoints):
        raise ValueError("checkpoint coverage/order differs")
    changed_recognition = []
    for old, new in zip(*checkpoints):
        old_audio, new_audio = old["recognition"], new["recognition"]
        old_clips = old_audio["clips"] if old_audio else None
        new_clips = new_audio["clips"] if new_audio else None
        if old_clips != new_clips:
            changed_recognition.append(old["result"]["submission"]["id"])
    output.mkdir(parents=True)
    report = {"metric": "lifemate-local-approx-v1", "local_approximation": True,
              "changed_recognition_ids": changed_recognition,
              "limitation": "observed local hardware timings, not official A30 scores; synchronous organizer/filesystem work can overrun"}
    for name, run in (("before", args.before), ("after", args.after)):
        score_main(["--predictions", str(run / "predictions.jsonl"), "--traces", str(run / "traces.jsonl"),
            "--ids-file", str(args.ids_file), "--output-dir", str(output / name)])
        samples = read_jsonl(output / name / "samples.jsonl")
        rows = read_jsonl(run / "preview.jsonl")
        predictions = read_jsonl(run / "predictions.jsonl")
        if [{k: v for k, v in r.items() if k != "time"} for r in rows] != predictions:
            raise ValueError("timed exports differ from actual scored predictions")
        report[name] = {**timed_metrics(samples, rows), "artifacts": {
            filename: sha(run / filename) for filename in ("manifest.json", "checkpoint.jsonl", "predictions.jsonl", "traces.jsonl", "preview.jsonl")}}
    report["delta_after_minus_before"] = {k: report["after"][k] - report["before"][k]
        for k in report["before"] if k not in ("artifacts", "n_samples")}
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
