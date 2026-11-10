#!/bin/bash
# DRAFT entry point required by the organizer guide: reads /data, writes /result/submission.jsonl, prints load/predict times.
set -euo pipefail
cd /code
export HF_HOME="${HF_HOME:-/code/saved_models/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "[predict.sh] started $(date -u +%FT%TZ)"
/opt/venv-agent/bin/python /code/predict.py
echo "[predict.sh] finished $(date -u +%FT%TZ)"
