#!/bin/bash
# On the rented GPU (Linux, NVIDIA driver >= 570 for CUDA 12.8): unpack, build the agent environment, download the
# pinned Qwen3.5-4B (public, no token needed) and run the unit tests. Takes ~10-20 min, mostly downloads.
# Usage: bash setup.sh /path/to/zaloai-rental.tar
set -euo pipefail
TAR=${1:?usage: setup.sh /path/to/zaloai-rental.tar}
# Same absolute path as on the laptop: the ASR transcripts' manifest records the ASR model folder's path.
ROOT=/mnt/c/Users/Yoshin/Downloads/ZaloAI/ZaloAIChallenge
mkdir -p "$ROOT" && tar -xf "$TAR" -C "$ROOT" && cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v gcc >/dev/null || { apt-get update -qq && apt-get install -y -qq build-essential; }  # Triton compiles helpers
command -v tmux >/dev/null || apt-get install -y -qq tmux
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv venv --python 3.12 .runtime/agent-venv
uv pip install --python .runtime/agent-venv/bin/python --index-strategy unsafe-best-match \
  -r requirements/agent-benchmark-linux-cu128.txt
HF_HOME="$ROOT/.runtime/huggingface" .runtime/agent-venv/bin/hf download Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
PYTHONUTF8=1 .runtime/agent-venv/bin/python -B -m unittest discover -s tests 2>&1 | tail -3
echo "Setup done. Next: cd $ROOT && scripts/rental/run.sh bf16 --limit 3   (smoke test, ~3 min)"
