"""Capture first-boot inference settings from an audit, without quality selection."""
import argparse
import json
from pathlib import Path

from codes.agent.audio_inputs import sha
from codes.agent.kernel_profile import capture
from .score import read_jsonl, strict_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a fresh profile path")
    summary_path, samples_path = args.run_dir / "summary.json", args.run_dir / "samples.jsonl"
    summary = strict_json(summary_path.read_text())
    rows = [r for r in read_jsonl(samples_path) if r["boot"] == 0]
    if not rows:
        raise ValueError("no first-boot observations")
    snapshot = rows[-1]["generations"][0]["audit"]["kernels_after"]
    profile = capture(summary["worker_provenance"][0]["llm"], snapshot)
    profile["capture_artifacts"] = {"summary_sha256": sha(summary_path), "samples_sha256": sha(samples_path)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
    print(f"Captured {len(profile['kernels'])} kernels; no quality-based selection")


if __name__ == "__main__":
    main()
