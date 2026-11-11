"""Train-only scoring of saved predictions; no models, tools, state reads or replay.

This is a local approximation of the published metric, not an organizer score.
The gold identity check is a harness check and must not be called agent accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics

from codes.agent.audio_inputs import sha
from codes.agent.submission import validate_rows
from .matching import METRIC_VERSION, catalog_tools, score_sample
from .replay import load_records


ROOT = Path(__file__).resolve().parents[2]


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(text):
    def reject(value):
        raise ValueError(f"non-finite JSON: {value}")
    def number(value):
        result = float(value)
        if not math.isfinite(result):
            reject(value)
        return result
    return json.loads(text, object_pairs_hook=_object, parse_constant=reject, parse_float=number)


def read_jsonl(path):
    return [strict_json(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def selected_ids(records, document, digest):
    available = [r["id"] for r in records]
    if document is None:
        return available
    if document.get("source_split", "train") != "train" or document.get("dataset_sha256") != digest:
        raise ValueError("ID manifest does not describe this train dataset")
    ids = document.get("ids")
    if (not isinstance(ids, list) or not ids or any(not isinstance(s, str) for s in ids)
            or len(ids) != len(set(ids)) or not set(ids) <= set(available)):
        raise ValueError("invalid, duplicate or unknown evaluation IDs")
    wanted = set(ids)
    return [sid for sid in available if sid in wanted]


def expected_hashes(replay_dir, *, dataset_sha256, kit_version, ids):
    summary_path, samples_path = replay_dir / "summary.json", replay_dir / "samples.jsonl"
    summary = strict_json(summary_path.read_text(encoding="utf-8"))
    if summary.get("mode") != "gold_replay" or summary.get("records_sha256") != dataset_sha256:
        raise ValueError("gold replay dataset/mode provenance differs")
    if summary.get("kit_version") != kit_version:
        raise ValueError("gold replay kit version differs")
    hashes, seen = {}, set()
    for row in read_jsonl(samples_path):
        sid = row["id"]
        if sid in seen:
            raise ValueError("duplicate replay sample ID")
        seen.add(sid)
        if sid not in ids:
            continue
        digest = row.get("expected_state_hash")
        if (row.get("passed") is not True or digest != row.get("actual_state_hash")
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError(f"unverified expected hash for {sid}")
        hashes[sid] = digest
    if set(hashes) != set(ids):
        raise ValueError("gold replay does not cover all selected IDs")
    return hashes


def attach_traces(scores, predictions, traces):
    mapped = {}
    for trace in traces:
        row = trace.get("submission")
        if not isinstance(row, dict) or row.get("id") in mapped:
            raise ValueError("missing/duplicate trace submission")
        mapped[row["id"]] = trace
    if set(mapped) != {r["id"] for r in predictions}:
        raise ValueError("trace IDs differ from prediction coverage")
    for score, prediction in zip(scores, predictions):
        trace = mapped[prediction["id"]]
        if json.dumps(trace["submission"], sort_keys=True) != json.dumps(prediction, sort_keys=True):
            raise ValueError("trace submission differs from predictions")
        if trace.get("status") not in ("completed", "failed") or not isinstance(trace.get("termination_reason"), str):
            raise ValueError("trace status/termination missing")
        elapsed = trace.get("elapsed_seconds")
        if isinstance(elapsed, bool) or not isinstance(elapsed, (float, int)) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid trace timing")
        events = trace.get("trace")
        if not isinstance(events, list):
            raise ValueError("trace events missing")
        calls = [{"name": e["name"], "arguments": e["arguments"]} for e in events if e["event"] == "call_started"]
        if json.dumps(calls, sort_keys=True) != json.dumps(prediction["tool_calls"], sort_keys=True):
            raise ValueError("trace executed-call events differ from exported calls")
        score.update(controller_status=trace["status"], termination_reason=trace["termination_reason"],
            elapsed_seconds=elapsed, production_backend=trace.get("production_backend"),
            parse_error_events=sum(e["event"] == "parse_error" for e in events),
            guard_blocks=sum(e["event"] == "guard" and e["result"].get("ok") is not True for e in events),
            business_failure_results=sum(e["event"] == "tool_result" and (
                e["result"].get("ok") is not True or e["result"].get("done") is False) for e in events))


def evaluate(records, predictions, hashes, tools, *, split="train", traces=None):
    if split != "train":
        raise ValueError("prediction scoring is train-only")
    ids = [r["id"] for r in records]
    validate_rows(predictions, ids)
    by_id = {p["id"]: p for p in predictions}
    ordered = [by_id[sid] for sid in ids]
    scores = [score_sample(p, r["label"]["tool_calls"], hashes[r["id"]], tools) for r, p in zip(records, ordered)]
    if not scores:
        raise ValueError("cannot score an empty dataset")
    if traces is not None:
        attach_traces(scores, ordered, traces)
    summary = {"metric": METRIC_VERSION, "local_approximation": True, "n_samples": len(scores),
        "local_score_100": 100 * statistics.mean(r["sample_score"] for r in scores),
        "mean_call_f1": statistics.mean(r["call_f1"] for r in scores),
        "state_match_count": sum(r["state_match"] for r in scores),
        "strict_success_count": sum(r["strict_calls_and_state"] for r in scores),
        "mean_strict_call_f1": statistics.mean(r["strict_call_f1"] for r in scores),
        "n_predicted_calls": sum(r["n_predicted"] for r in scores), "n_gold_calls": sum(r["n_gold"] for r in scores),
        "n_matched_calls": sum(r["n_matched"] for r in scores),
        "analytical_empty_call_baseline_score_100": 100 * sum(not r["label"]["tool_calls"] for r in records) / len(records),
        "empty_baseline_note": "Computed analytically with valid empty-call snapshots; no fake hashes, baseline environments or prediction files created.",
        "trace_status_available": traces is not None}
    outcome = {}
    for record, score in zip(records, scores):
        gold = record["label"]["tool_calls"]
        key = "no_call" if not gold else "clarification" if any(c["name"] == "sys.ask_missing_info" for c in gold) else "single_call" if len(gold) == 1 else "multi_call"
        outcome.setdefault(key, []).append(score["sample_score"])
    summary["by_outcome"] = {k: {"n_samples": len(v), "local_score_100": 100 * statistics.mean(v)} for k, v in outcome.items()}
    if traces is not None:
        summary.update(terminations=dict(Counter(r["termination_reason"] for r in scores)),
            controller_completed=sum(r["controller_status"] == "completed" for r in scores),
            latency_median=statistics.median(r["elapsed_seconds"] for r in scores),
            latency_max=max(r["elapsed_seconds"] for r in scores),
            parse_error_events=sum(r["parse_error_events"] for r in scores),
            guard_blocks=sum(r["guard_blocks"] for r in scores),
            business_failure_results=sum(r["business_failure_results"] for r in scores))
        summary["timing_scope"] = "controller elapsed from saved traces; not complete ASR/harness latency"
    return scores, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split", choices=("train",), default="train")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predictions", type=Path)
    mode.add_argument("--self-check", action="store_true")
    parser.add_argument("--ids-file", type=Path)
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--replay-dir", type=Path, default=ROOT / "reports/gold-replay")
    parser.add_argument("--spec", type=Path, default=ROOT / "configs/lifemate_scoring_spec.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    if output.is_relative_to(data) or output.exists():
        parser.error("choose a new scoring output directory outside organizer data")
    if args.self_check and args.traces:
        parser.error("gold identity checks cannot use inference traces")
    records, digest = load_records(data / "train/train.jsonl")
    spec = strict_json(args.spec.read_text(encoding="utf-8"))
    if spec.get("metric") != METRIC_VERSION:
        parser.error("scoring specification version differs")
    ids_document = strict_json(args.ids_file.read_text(encoding="utf-8")) if args.ids_file else None
    ids = selected_ids(records, ids_document, digest)
    wanted = set(ids)
    selected = [r for r in records if r["id"] in wanted]
    version = (data / "VERSION").read_text(encoding="utf-8").strip() if (data / "VERSION").is_file() else None
    hashes = expected_hashes(args.replay_dir, dataset_sha256=digest, kit_version=version, ids=set(ids))
    catalog_path = data / "train/train_tools_catalog.json"
    if ids_document and ids_document.get("catalog_sha256", sha(catalog_path)) != sha(catalog_path):
        raise ValueError("ID manifest catalog provenance differs")
    tools = catalog_tools(strict_json(catalog_path.read_text(encoding="utf-8")))
    predictions = ([{"id": r["id"], "tool_calls": r["label"]["tool_calls"], "state_hash": hashes[r["id"]]} for r in selected]
                   if args.self_check else read_jsonl(args.predictions))
    traces = read_jsonl(args.traces) if args.traces else None
    scores, summary = evaluate(selected, predictions, hashes, tools, traces=traces)
    if args.self_check and any(r["sample_score"] != 1 for r in scores):
        raise ValueError("gold identity self-check failed")
    summary["provenance"] = {"mode": "gold_identity_self_check_not_agent_accuracy" if args.self_check else "saved_train_predictions",
        "dataset_sha256": digest, "catalog_sha256": sha(catalog_path), "kit_version": version,
        "ids": ids, "ids_file_sha256": sha(args.ids_file) if args.ids_file else None,
        "predictions_sha256": sha(args.predictions) if args.predictions else None,
        "traces_sha256": sha(args.traces) if args.traces else None,
        "replay_summary_sha256": sha(args.replay_dir / "summary.json"),
        "replay_samples_sha256": sha(args.replay_dir / "samples.jsonl"), "spec_sha256": sha(args.spec),
        "source_sha256": {name: sha(Path(__file__).parent / name) for name in ("score.py", "matching.py")}}
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "samples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scores), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("metric", "local_approximation", "n_samples", "local_score_100",
                                            "state_match_count", "strict_success_count")}, indent=2))


if __name__ == "__main__":
    main()
