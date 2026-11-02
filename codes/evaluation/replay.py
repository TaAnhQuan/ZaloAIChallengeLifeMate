"""Replay train labels through the organizer's ToolEnv; Python standard library only.

This checks dataset/runtime consistency, not prediction quality or competition F1.
State snapshots are obtained through the documented training/debug API get_state().
No environment files are opened by this module, and history is never replayed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKS = (
    "all_calls_ok",
    "tool_results_match",
    "call_log_match",
    "state_hash_match",
)


def load_records(path: Path) -> tuple[list[dict], str]:
    """Validate labels before opening any environments; retain input provenance."""
    raw = path.read_bytes()
    records, seen = [], set()
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        sid = record.get("id")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"line {line_number}: missing sample id")
        if sid in seen:
            raise ValueError(f"line {line_number}: duplicate sample id {sid!r}")
        label = record.get("label", {})
        calls, results = label.get("tool_calls"), label.get("tool_results")
        if not isinstance(calls, list) or not isinstance(results, list):
            raise ValueError(f"{sid}: tool_calls and tool_results must be lists")
        if len(calls) != len(results):
            raise ValueError(f"{sid}: tool_calls/tool_results length mismatch")
        if not isinstance(label.get("final_state"), dict):
            raise ValueError(f"{sid}: final_state must be an app-state mapping")
        for call in calls:
            if (not isinstance(call, dict)
                    or not isinstance(call.get("name"), str)
                    or not isinstance(call.get("arguments"), dict)):
                raise ValueError(f"{sid}: malformed gold call")
        records.append(record)
        seen.add(sid)
    if not records:
        raise ValueError(f"no labeled records in {path}")
    return records, hashlib.sha256(raw).hexdigest()


def load_runtime(data_root: Path):
    """Use the train package and refuse a different split already in this process."""
    package_root = (data_root / "train" / "zaic_tools").resolve()
    if not (package_root / "__init__.py").is_file():
        raise FileNotFoundError(f"train tool package not found: {package_root}")
    if not (data_root / "train" / "train_tools_catalog.json").is_file():
        raise FileNotFoundError("train_tools_catalog.json not found")
    for name, module in list(sys.modules.items()):
        if name == "zaic_tools" or name.startswith("zaic_tools."):
            source = getattr(module, "__file__", None)
            if source is None or not Path(source).resolve().is_relative_to(package_root):
                raise RuntimeError(
                    "A different zaic_tools package is already imported; "
                    "run the evaluator in a fresh Python process."
                )
    sys.path.insert(0, str(package_root.parent))
    runtime = importlib.import_module("zaic_tools")
    if not Path(runtime.__file__).resolve().is_relative_to(package_root):
        raise RuntimeError("Imported zaic_tools does not belong to the train split")
    return runtime


def replay_sample(record: dict, *, data_root: Path, tool_env, hash_state) -> dict:
    """Open exactly one session and check a single train sample."""
    started = time.perf_counter()
    sid, label = record["id"], record["label"]
    calls = label["tool_calls"]
    row = {"id": sid, "n_calls": len(calls), "passed": False}
    try:
        env = tool_env("train", sid, root=data_root)
        # final_state contains whole snapshots of changed apps. Unchanged apps
        # must remain at their initial values; checking only changed apps misses
        # unintended mutations. This API is for label checking, never agent input.
        expected_state = {**env.get_state(), **label["final_state"]}
        expected_hash = hash_state(expected_state)
        results = [env.call(c["name"], c["arguments"]) for c in calls]
        actual_state = env.get_state()
        actual_hash = env.get_state_hash()
        checks = {
            "all_calls_ok": all(r.get("ok") is True for r in results),
            "tool_results_match": results == label["tool_results"],
            "call_log_match": env.get_tool_calls() == calls,
            "state_hash_match": actual_hash == expected_hash,
        }
        row.update(
            checks=checks,
            passed=all(checks.values()),
            exact_state_match=actual_state == expected_state,
            expected_state_hash=expected_hash,
            actual_state_hash=actual_hash,
            rejected_call_indices=[i for i, r in enumerate(results) if r.get("ok") is not True],
            result_mismatch_indices=[
                i for i, (actual, expected) in enumerate(zip(results, label["tool_results"]))
                if actual != expected
            ],
            state_mismatch_apps=sorted(
                app for app in actual_state.keys() | expected_state.keys()
                if app not in actual_state or app not in expected_state
                or actual_state[app] != expected_state[app]
            ),
        )
    except Exception as exc:
        # A broken sample must not hide the status of the remaining samples.
        row.update(checks={name: False for name in CHECKS},
                   error={"type": type(exc).__name__, "message": str(exc)})
    row["elapsed_seconds"] = round(time.perf_counter() - started, 6)
    return row


def summarize(rows: list[dict]) -> dict:
    total = len(rows)
    if not total:
        raise ValueError("cannot summarize an empty run")
    return {
        "n_samples": total,
        "n_calls": sum(r["n_calls"] for r in rows),
        "n_passed": sum(r["passed"] for r in rows),
        "n_failed": sum(not r["passed"] for r in rows),
        "check_pass_counts": {name: sum(r["checks"][name] for r in rows) for name in CHECKS},
        "n_exact_state_matches": sum(r.get("exact_state_match", False) for r in rows),
        "n_errors": sum("error" in r for r in rows),
        "failed_ids": [r["id"] for r in rows if not r["passed"]],
        "exact_state_mismatch_ids": [r["id"] for r in rows if r.get("exact_state_match") is False],
    }


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "gold-replay")
    parser.add_argument("--limit", type=positive_int, help="check only the first N train samples")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    data_root, output_dir = args.data_root.resolve(), args.output_dir.resolve()
    # Reports must never overwrite anything in the organizer's data package.
    if output_dir.is_relative_to(data_root):
        parser.error("--output-dir must be outside --data-root")
    try:
        records, records_hash = load_records(data_root / "train" / "train.jsonl")
        runtime = load_runtime(data_root)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 2
    selected = records[:args.limit] if args.limit is not None else records
    rows = []
    for i, record in enumerate(selected, 1):
        rows.append(replay_sample(record, data_root=data_root,
                                  tool_env=runtime.ToolEnv, hash_state=runtime.state_hash))
        if i % 100 == 0 or i == len(selected):
            print(f"Replayed {i}/{len(selected)}", flush=True)
    summary = summarize(rows)
    version_path = data_root / "VERSION"
    summary.update(
        mode="gold_replay",
        scope="full_train" if len(selected) == len(records) else "train_subset",
        n_available=len(records),
        data_root=str(data_root),
        tool_package=str(Path(runtime.__file__).resolve()),
        kit_version=version_path.read_text(encoding="utf-8").strip() if version_path.is_file() else None,
        records_sha256=records_hash,
        python_version=sys.version.split()[0],
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Passed: {summary['n_passed']}/{summary['n_samples']}; "
          f"calls: {summary['n_calls']}; exceptions: {summary['n_errors']}")
    for name, count in summary["check_pass_counts"].items():
        print(f"  {name}: {count}/{summary['n_samples']}")
    print(f"Exact state matches (diagnostic): {summary['n_exact_state_matches']}/{summary['n_samples']}")
    print(f"Reports: {output_dir}")
    return 0 if summary["n_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
