"""Score a complete saved train benchmark and optionally join verified ASR timing.

No inference, ToolEnv construction or replay occurs here. Predictions are the
actual exported submissions, including unsuccessful executed calls.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from codes.agent.audio_inputs import sha
from codes.agent.recognition import ROOT, load_recognition, selected_inputs
from codes.agent.submission import validate_rows
from .score import attach_traces, main as score_main, read_jsonl, strict_json


def predictions_from_traces(traces, ids, allow_non_production=False):
    predictions = [trace.get("submission") for trace in traces]
    validate_rows(predictions, ids)
    if not allow_non_production and any(trace.get("production_backend") is not True for trace in traces):
        raise ValueError("benchmark report requires actual production-backend traces")
    # This checks executed-call/export agreement and includes unsuccessful calls.
    attach_traces([{} for _ in predictions], predictions, traces)
    return predictions


def timing_report(traces, asr_rows=None):
    ids = [t["submission"]["id"] for t in traces]
    audio = {r["id"]: r["asr_seconds"] for r in asr_rows} if asr_rows is not None else None
    if audio is not None and (len(audio) != len(asr_rows) or set(audio) != set(ids)):
        raise ValueError("ASR timing coverage differs")
    times = [t["elapsed_seconds"] + (audio[t["submission"]["id"]] if audio is not None else 0)
             for t in traces]
    if not times:
        raise ValueError("no timing samples")
    ordered = sorted(times)
    return {"n_samples": len(times), "median_seconds": statistics.median(times),
            "p95_seconds": ordered[min(len(ordered) - 1, int(len(ordered) * .95))],
            "max_seconds": max(times), "within_30s": sum(t <= 30 for t in times),
            "scope": "ASR + agent processing" if audio is not None else "agent controller only",
            "limitation": "excludes startup, preparation, queueing and export; not harness compliance",
            "samples": [{"id": sid, "seconds": t} for sid, t in zip(ids, times)]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--recognition-run", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--replay-dir", type=Path, default=ROOT / "reports/gold-replay")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-non-production", action="store_true",
                        help="score traces from a development backend (e.g. Ollama); the report is labelled")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or output.is_relative_to(args.data_root.resolve()):
        parser.error("choose a fresh report directory outside organizer data")
    records, _, selection = selected_inputs(args.data_root, "train", args.ids_file)
    manifest_path, traces_path = args.run_dir / "manifest.json", args.run_dir / "traces.jsonl"
    manifest = strict_json(manifest_path.read_text(encoding="utf-8"))
    ids = [r["id"] for r in records]
    if (set(manifest.get("ids", [])) != set(ids) or len(manifest.get("ids", [])) != len(ids) or
            manifest.get("suite_sha256") != sha(args.ids_file) or
            any(manifest.get(k) != selection[k] for k in ("dataset_sha256", "catalog_sha256"))):
        raise ValueError("benchmark manifest selection/provenance differs")
    traces = read_jsonl(traces_path)
    if [t.get("submission", {}).get("id") for t in traces if isinstance(t.get("submission"), dict)] != manifest["ids"]:
        raise ValueError("benchmark trace order/coverage differs")
    predictions = predictions_from_traces(traces, ids, args.allow_non_production)
    asr_rows, asr_provenance = None, None
    if args.recognition_run:
        if manifest.get("text_mode") != "verified_asr":
            raise ValueError("ASR timing requires a verified_asr benchmark")
        _, asr_rows, asr_provenance = load_recognition(args.recognition_run, data_root=args.data_root,
            split="train", ids_file=args.ids_file)
        if manifest.get("transcripts") != asr_provenance:
            raise ValueError("benchmark recognition provenance differs")
    elif manifest.get("text_mode") == "verified_asr":
        raise ValueError("verified_asr report requires --recognition-run")
    timing = timing_report(traces, asr_rows)
    output.mkdir(parents=True)
    predictions_path = output / "predictions.jsonl"
    predictions_path.write_text(''.join(json.dumps(p, ensure_ascii=False, allow_nan=False) + "\n" for p in predictions), encoding="utf-8")
    score_main(["--predictions", str(predictions_path), "--traces", str(traces_path),
                "--ids-file", str(args.ids_file), "--data-root", str(args.data_root),
                "--replay-dir", str(args.replay_dir), "--output-dir", str(output / "score")])
    report = {"benchmark_manifest_sha256": sha(manifest_path), "traces_sha256": sha(traces_path),
              "predictions_sha256": sha(predictions_path), "recognition": asr_provenance,
              "production_backend": all(t.get("production_backend") is True for t in traces),
              "backend": {k: manifest.get(k) for k in ("backend", "model_id", "revision", "parameter_size")},
              "timing": timing, "metric": "lifemate-local-approx-v1; not an organizer score"}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
