"""Capture a fixed FLA kernel profile tuned on a long neutral prompt (no dataset content).

`kernel_profile.capture` pins, per kernel, the setting of the first canonical tuner
key. Most chunk kernels' keys don't include sequence length, so in a normal boot
the setting is chosen on the short neutral warm-up and then used for every prompt
length. Profile v1 (captured that way) takes ~18 s to read a 10k-token prompt
against ~3.6 s when tuned on it.

This tool loads the model in a fresh process, runs ONE prefill on synthetic
filler of --tokens tokens before anything else, and takes each kernel's setting
from that pass. A short neutral generation then runs, and any kernel used only
there is added from that second pass. Settings are selected by Triton's own
timing on the neutral input, never by task data or scores.

    python -B -m codes.evaluation.capture_long_kernel_profile \\
        --output configs/kernel_profiles/qwen35-rtx5060-long-v2.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from codes.agent.backend import TransformersBackend
from codes.agent.backend_audit import kernel_state
from codes.agent.kernel_profile import capture

FILLER = '{"tool": "weather.get_forecast", "note": "Thời tiết hôm nay ở Hà Nội"} '


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a fresh profile path")
    backend = TransformersBackend("qwen3.5", constrain_json=True, audit=True)
    torch = backend.torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    ids = backend.tokenizer(FILLER * (args.tokens // 10 + 1), add_special_tokens=False)["input_ids"][:args.tokens]
    if len(ids) != args.tokens:
        raise ValueError("filler too short")
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        started = time.monotonic()
        backend.model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
    print(f"long prefill ({args.tokens} tokens, includes tuning): {time.monotonic() - started:.1f}s", flush=True)
    long_pass = kernel_state()
    profile = capture(backend.provenance, long_pass)
    backend.generate([{"role": "user", "content": 'Reply only with {"action":"finish"}.'}],
                     max_new_tokens=64, deadline=time.monotonic() + 120)
    added = capture(backend.provenance, kernel_state())["kernels"]
    added = {name: config for name, config in added.items() if name not in profile["kernels"]}
    profile["kernels"].update(added)
    profile["selection"] = (f"first canonical key after one neutral synthetic {args.tokens}-token prefill; "
                            "kernels first used in a short neutral generation added from that pass; "
                            "no label or quality selection")
    profile["capture_artifacts"] = {"tool": "codes.evaluation.capture_long_kernel_profile",
                                    "long_prefill_tokens": args.tokens,
                                    "kernels_from_long_prefill": sorted(set(profile["kernels"]) - set(added)),
                                    "kernels_from_short_generation": sorted(added)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
    print(f"Captured {len(profile['kernels'])} kernels ({len(added)} from the short generation) -> {args.output}")


if __name__ == "__main__":
    main()
