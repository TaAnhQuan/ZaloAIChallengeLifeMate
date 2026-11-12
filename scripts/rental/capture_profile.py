"""Capture a fixed-kernel profile for this GPU and precision from a neutral warm-up (no task data, no labels).

Same selection rule as configs/kernel_profiles/qwen35-rtx5060-v1.json (plans/archive/agent/BACKEND_REPEATABILITY.md):
first audited boot, first canonical key per FLA autotuner. Without a profile, Triton re-benchmarks the linear-attention
kernels in every process and for new input shapes, which costs seconds per step and makes outputs vary between runs.
The warm-up uses filler text of a short and a typical prompt length, so the prefill (chunked) kernels all run.

Usage: python -B scripts/rental/capture_profile.py --precision bf16 --output configs/kernel_profiles/<name>.json
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.agent.backend import PRECISIONS, TransformersBackend  # noqa: E402
from codes.agent.backend_audit import kernel_state  # noqa: E402
from codes.agent.kernel_profile import capture  # noqa: E402

FILLER = "Đây là đoạn văn bản khởi động, không chứa dữ liệu của bài toán. "


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=PRECISIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a fresh profile path")
    backend = TransformersBackend("qwen3.5", constrain_json=False, audit=True, precision=args.precision)
    for repeats in (20, 400):  # roughly 300 and 6,500 prompt tokens
        messages = [{"role": "user", "content": FILLER * repeats + "Trả lời: OK"}]
        try:
            backend.generate(messages, max_new_tokens=4, deadline=time.monotonic() + 600)
        except RuntimeError as error:  # the token cap is expected; the kernels have already run
            if "token limit" not in str(error):
                raise
        print(f"warm-up: {backend.generations[-1]['input_tokens']} tokens, "
              f"{backend.generations[-1]['seconds']:.1f} s", flush=True)
    profile = capture(backend.provenance, kernel_state())
    profile["capture"] = {"method": "scripts/rental/capture_profile.py neutral warm-up", "precision": args.precision}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Captured {len(profile['kernels'])} kernels for {profile['runtime']['gpu']} at {args.precision}: {args.output}")


if __name__ == "__main__":
    main()
