#!/bin/bash
# On the rented GPU: the same 200-case validation run as the laptop's 35.16 run (small-run1 ASR text, all four
# release flags, 28 s agent budget), at the chosen LLM precision, then the local score report.
# The laptop's kernel profile is specific to its GPU; without KERNEL_PROFILE, Triton re-tunes kernels in the run.
# Usage: [KERNEL_PROFILE=configs/kernel_profiles/x.json] [BUDGET=28] scripts/rental/run.sh nf4|bf16 [--limit N]
# (with --limit: smoke test, no report). Capture a profile for this GPU first: scripts/rental/capture_profile.py.
set -euo pipefail
PRECISION=${1:?usage: run.sh nf4|bf16 [--limit N]}; shift
cd /mnt/c/Users/Yoshin/Downloads/ZaloAI/ZaloAIChallenge
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/GeForce //; s/ /-/g')
BUDGET=${BUDGET:-28}
OUT=reports/rental/$GPU-$PRECISION$([ -n "${KERNEL_PROFILE:-}" ] && echo -profile || true)$([ "$BUDGET" != 28 ] && echo "-s$BUDGET" || true)$([ $# -gt 0 ] && echo "-smoke-$(date +%H%M%S)" || true)
mkdir -p reports/rental
export HF_HOME="$PWD/.runtime/huggingface" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTHONHASHSEED=0 \
       TRITON_CACHE_DIR=/tmp/zaloai-triton-cache
PY=.runtime/agent-venv/bin/python
$PY -u -B -m codes.agent.benchmark --backend transformers --model qwen3.5 --precision "$PRECISION" \
  --suite splits/val_ids.json --protocol grounded --constrain-json --guard-mode enforce \
  --demonstrations configs/agent_demonstrations_v1.json \
  --text-mode verified_asr --recognition-run reports/validation-asr-small-run1-beam5 --seconds "$BUDGET" \
  --argument-policy configs/argument_policy_v2.json --clarification-policy configs/clarification_policy_v1_1.json \
  --number-hints --contact-canonical --contact-recovery --date-hints \
  ${KERNEL_PROFILE:+--kernel-profile "$KERNEL_PROFILE"} --output-dir "$OUT" "$@" 2>&1 | grep --line-buffered -v "Loading weights" | tee "$OUT.log"
[ $# -gt 0 ] && { echo "Smoke run done: $OUT"; exit 0; }
$PY -B -m codes.evaluation.benchmark_report --run-dir "$OUT" --ids-file splits/val_ids.json \
  --recognition-run reports/validation-asr-small-run1-beam5 --output-dir "$OUT-report" > "$OUT-report.log" 2>&1
$PY - "$OUT" <<'PY'
import json, sys
s = json.load(open(sys.argv[1] + "-report/score/summary.json"))
print(f"{sys.argv[1]}: local score {s['local_score_100']:.2f}, state matches {s['state_match_count']}, "
      f"stops {s['terminations']}, median latency {s['latency_median']:.1f} s")
PY
