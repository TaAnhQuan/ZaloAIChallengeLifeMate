#!/bin/bash
# One 200-case validation run with the RELEASE agent settings (read from configs/release_agent_v1.json), plus any extra
# benchmark flags for the change under test, then the local score and the error analysis. ~45 min on an RTX 5060 laptop.
#
#   KERNEL_PROFILE=configs/kernel_profiles/<this-gpu>.json scripts/validation_run.sh <run-name> [extra benchmark flags]
#
# A/B rule (plans/agent/OPEN_WORK_DIVISION.md, Nov 13): compare a change only with a baseline run (no extra flags) made on
# the SAME machine with the SAME kernel profile. Capture a profile for a new GPU once with
# scripts/rental/capture_profile.py --precision nf4. Needs reports/gold-replay and reports/validation-asr-small-run1-beam5
# made on this machine (setup in the plan). On the laptop (WSL), set CC to the zig wrapper as codes/agent/README.md says.
# Output: reports/policy-ab-v1/<run-name>{,-report,.log}; error analysis in reports/policy-ab-v1/error-analysis-<run-name>.
set -euo pipefail
NAME=${1:?usage: KERNEL_PROFILE=... scripts/validation_run.sh <run-name> [extra benchmark flags]}; shift
: "${KERNEL_PROFILE:?set KERNEL_PROFILE to the kernel profile of this GPU (A/B runs need fixed kernels)}"
cd "$(dirname "$0")/.."
PY=${PY:-.runtime/agent-venv/bin/python}
OUT=reports/policy-ab-v1/$NAME
[ -e "$OUT" ] && { echo "$OUT exists; choose a new run name" >&2; exit 2; }
mkdir -p reports/policy-ab-v1
export HF_HOME="${HF_HOME:-$PWD/.runtime/huggingface}" HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTHONHASHSEED=0 \
       TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/zaloai-triton-cache}"
# Release settings -> benchmark flags (demonstrations, policies, guard mode, every flag that is true).
mapfile -t RELEASE < <($PY - <<'PY'
import json
c = json.load(open("configs/release_agent_v1.json", encoding="utf-8"))
print("--guard-mode"); print(c.get("guard_mode", "enforce"))
for key in ("demonstrations", "argument_policy", "clarification_policy"):
    if c.get(key):
        print("--" + key.replace("_", "-")); print(c[key])
for key, value in c.items():
    if value is True:
        print("--" + key.replace("_", "-"))
PY
)
echo "Release flags: ${RELEASE[*]} | extra: $*"
$PY -u -B -m codes.agent.benchmark --backend transformers --model qwen3.5 --suite splits/val_ids.json \
  --protocol grounded --constrain-json --text-mode verified_asr --recognition-run reports/validation-asr-small-run1-beam5 \
  --seconds 28 --kernel-profile "$KERNEL_PROFILE" "${RELEASE[@]}" "$@" --output-dir "$OUT" 2>&1 \
  | grep --line-buffered -v "Loading weights" | tee "$OUT.log"
$PY -B -m codes.evaluation.benchmark_report --run-dir "$OUT" --ids-file splits/val_ids.json \
  --recognition-run reports/validation-asr-small-run1-beam5 --output-dir "$OUT-report" > "$OUT-report.log" 2>&1
$PY -B -m codes.evaluation.error_analysis --run "$OUT-report" --traces "$OUT" \
  --output-dir "reports/policy-ab-v1/error-analysis-$NAME" > /dev/null 2>&1 || echo "error analysis failed (see above)"
$PY - "$OUT" <<'PY'
import json, sys
s = json.load(open(sys.argv[1] + "-report/score/summary.json"))
print(f"{sys.argv[1]}: local score {s['local_score_100']:.2f}, state matches {s['state_match_count']}, "
      f"fully correct {s['strict_success_count']}, stops {s['terminations']}, median latency {s['latency_median']:.1f} s")
PY
