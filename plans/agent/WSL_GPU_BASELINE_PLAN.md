# WSL GPU environment and release-settings baseline on the RTX 3060 (task T0)

## Context

`plans/agent/OPEN_WORK_DIVISION.md` (replan of Nov 13, commit 757f370) makes both members work on the agent until the
quality freeze (Nov 14, 23:59). TaAnhQuan's task **T0** is a second machine: a Linux (WSL) GPU environment, a kernel
profile for this GPU, the validation ASR run with small-run1 and a **baseline run of the release settings**. Q2
(argument conventions v3) and Q3 (free-text arguments) can only be accepted by A/B against a baseline made on the
same machine with the same kernel profile (scores from different GPUs are never compared). This machine: Windows 11,
RTX 3060 12 GB (driver 610.88, fine for CUDA 12.8), 15.9 GB RAM, WSL2 distro `Ubuntu-22.04` (Stopped, vhdx 5.3 GB on
C:), C: 11.4 GB free, D: 47.5 GB free. No Python 3.12 or compiler in WSL yet.

The baseline will not equal minhnk7's 40.45 (different GPU numerics, more deadline stops on a 3060); it only has to be
stable on this machine.

## Facts that shape the plan (verified)

- Project and caches stay on D:. Everything below lives in `/mnt/d/Code/ZaloAIChallenge`; nothing large goes on C:.
- A Linux wheelhouse already exists: `.runtime/wheelhouse/wheels` (116 cp312 manylinux wheels, 3.8 GB, each sha256
  verified, including the 14 `nvidia-*` libraries and `triton` that torch needs). It covers
  `requirements/agent-benchmark-linux-cu128.txt` (torch 2.7.1+cu128, transformers 5.22.1, bitsandbytes, FLA 0.6.0,
  fla-core, einops, lm-format-enforcer ...) and `docker/requirements-asr.txt` (transformers 4.57.1 ...). Install offline
  from it; no multi-GB download is needed.
- The Windows venvs `.runtime/agent-venv` and `.runtime/asr-venv` have the Windows layout (`Scripts/`) and stay
  untouched. The WSL venvs get new names. `scripts/validation_run.sh` accepts `PY=...` for the interpreter.
- Qwen3.5-4B (revision 851bf6e8) and PhoWhisper-small are cached in `.runtime/huggingface` (9.7 GB, D:); use it with
  `HF_HUB_OFFLINE=1`.
- `reports/gold-replay` exists; the benchmark only checks its `records_sha256`, so it is reused (no path inside).
- The recognition run is the problem: `codes/agent/recognition.py::_custom_model` records the ASR model folder as an
  absolute path and rejects a run whose folder is missing. A run made on Windows (`D:\...`) cannot be loaded in WSL, so
  `reports/validation-asr-small-run1-beam5` must be created again inside WSL (this is also what T0 step 2 asks for).
  Hash verification is not touched or bypassed.
- GPU kernels: no kernel profile for the RTX 3060 exists (`configs/kernel_profiles/` has 3090 and 5060 only).
- Rules kept: one GPU job at a time (Docker Desktop and Ollama closed or unloaded), long jobs in the background with
  logs, new output folders only, never overwrite old runs, no commits unless asked, no uploads.

## Decision already taken with the user

A fresh validation ASR decode in WSL is a **4th validation look** (the counter in
`reports/asr/round2/validation_looks.json` stops at 3). Approved as a **provenance re-run only**: same model, same beam,
no selection on it. Record it in the look file and in `decision_log.md`, and check its transcripts against the
earlier ones (`training_code/asr_round2/compare_recognition.py` against
`reports/round2-runs/A3-parity-val/asr/recognized.jsonl`; expect identical, report any difference as a finding).

## Steps

### 0. WSL health and limits (user-side or with a time limit)
- `wsl -l -v` now answers (both distros Stopped, so the hang cleared). Close Docker Desktop and keep it closed during
  the whole run (it holds the WSL VM, RAM and `docker_data.vhdx`).
- Create `%USERPROFILE%\.wslconfig` (none exists):
  `[wsl2]` `memory=10GB` `swap=12GB` `swapFile=D:\\wsl-swap.vhdx` (default is 50% of RAM = 8 GB, too small to load
  Qwen shards next to the page cache). `wsl --shutdown` to apply. Leaves about 5.9 GB for Windows.
- Boot test with a timeout wrapper (never run a bare `wsl` command in the shell): `nvidia-smi`, and
  `ls /usr/lib/wsl/lib/libcuda.so*`. Expected: RTX 3060, 12288 MiB.

### 1. System tools in Ubuntu-22.04 (needs the sudo password: the user runs this one line)
`sudo apt-get update && sudo apt-get install -y build-essential python3-pip tmux`
(Triton compiles a launcher with gcc.) Then `python3 -m pip install --user uv`, `uv python install 3.12`
(a standalone CPython with headers, small download; Ubuntu 22.04 ships 3.10 and the wheels are cp312).

### 2. Two venvs on D:, offline from the wheelhouse
Environment: `UV_LINK_MODE=copy`, `UV_CACHE_DIR=/mnt/d/Code/ZaloAIChallenge/.runtime/uv-cache`.
- Agent: `uv venv --python 3.12 .runtime/wsl-agent-venv`;
  `uv pip install --python .runtime/wsl-agent-venv/bin/python --no-index --find-links .runtime/wheelhouse/wheels -r requirements/agent-benchmark-linux-cu128.txt`
- ASR: `uv venv --python 3.12 .runtime/wsl-asr-venv`; same install with `-r docker/requirements-asr.txt`.
- If pip names a missing wheel (the wheelhouse was resolved on Windows, so Linux-only markers can be missed, as with
  `terminado` earlier), fetch that one wheel with `.runtime/wheelhouse/dl.sh` (resumable curl + sha256) and retry.
- Checks per venv: `import torch` with `torch.cuda.is_available()` and device name; agent venv also `import fla,
  triton, bitsandbytes`. Then
  `PYTHONUTF8=1 .runtime/wsl-agent-venv/bin/python -B -m unittest discover -s tests` (should match the 465+ Windows
  result; failures reported separately).
- Runtime variables for every later command:
  `export HF_HOME=$PWD/.runtime/huggingface HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTHONHASHSEED=0 CC=gcc
  TRITON_LIBCUDA_PATH=/usr/lib/wsl/lib TRITON_CACHE_DIR=/tmp/zaloai-triton-cache`.

### 3. Validation ASR run in WSL (the 4th look, provenance only), ASR venv, GPU
```
.runtime/wsl-agent-venv/bin/python -B -m codes.agent.prepare_asr --split train --ids-file splits/val_ids.json \
  --asr-python .runtime/wsl-asr-venv/bin/python --asr-model-dir saved_models/asr --asr-beams 5 \
  --output-dir reports/validation-asr-small-run1-beam5
```
`saved_models/asr` is the shipped, manifest-verified copy of small-run1 (the verifier runs first and fails closed).
About 10 min. Before starting: append look 4 to `validation_looks.json` and a line to `decision_log.md`.
After: `compare_recognition.py` against the earlier transcripts and the WER (expect 13.2%).

### 4. Kernel profile for the RTX 3060 (agent venv, GPU)
`python -B scripts/rental/capture_profile.py --precision nf4 --output configs/kernel_profiles/qwen35-rtx3060-nf4-v1.json`
(neutral warm-up, no task data; a new tracked config file, left uncommitted for the user to decide). Not
`--kernel-warmup` for A/B runs: it picks kernels per boot and adds noise.

### 5. Smoke test, then the baseline
- Smoke: `KERNEL_PROFILE=configs/kernel_profiles/qwen35-rtx3060-nf4-v1.json PY=.runtime/wsl-agent-venv/bin/python
  scripts/validation_run.sh wsl3060-smoke --limit 3` (checks bank loading, kernels pinned, timing; its report step may
  complain about the partial id set, which is fine).
- Baseline (background in tmux, log to `reports/policy-ab-v1/wsl3060-release-baseline.log`), GPU exclusive:
  `KERNEL_PROFILE=... PY=.runtime/wsl-agent-venv/bin/python scripts/validation_run.sh wsl3060-release-baseline`
  It reads `configs/release_agent_v1.json` (demonstration bank, argument policy v2, clarification policy v1.1, number and
  date hints, contact canonical and recovery), runs the 200 cases at a 28 s budget, scores them and runs the error
  analysis. Expected 60-90 min on a 3060 (45 min on the 5060 laptop).
- Output: `reports/policy-ab-v1/wsl3060-release-baseline`, `...-report` (summary.json), `error-analysis-wsl3060-release-baseline`.
  Record score, state matches, strict successes, stops (deadline count) and median latency.

### 6. Hand-off and records
- Add the result and the three commands (`PY=...`, `KERNEL_PROFILE=...`) to `docs/asr_round2/issues.md` (issues
  found) and tell the user which flags are ready for A/B: Q2 (`configs/argument_policy_v3.json`) and Q3 afterwards.
- Save this plan in the repo as `plans/agent/WSL_GPU_BASELINE_PLAN.md` and link it from `plans/README.md` (CLAUDE.md
  rule: plans live in the repository, not only in `~/.claude/plans`); first action after approval.
- Do not tick the plan boxes or commit; the user decides. No uploads.

## Risks and fallbacks
- WSL hangs again (vmmemWSL / HCS timeout): wrapper with `Wait-Job -Timeout`; if it recurs, reboot, keep Docker
  Desktop closed, and report instead of retrying services. No `wsl --unregister`.
- RAM: if Qwen load still gets killed, raise `memory=` to 11GB and close other Windows apps; the swap file is on D:.
- I/O: venvs and the HF cache on `/mnt/d` (drvfs) make the first `import torch` and model load slow (minutes), not
  wrong. Triton's cache is in `/tmp` (ext4).
- 12 GB VRAM: NF4 4B plus KV for ~10k tokens fits; the ASR runs in a separate earlier process.
- More deadline stops than on the 5060 are expected and do not invalidate an A/B.

## Verification (done = all true)
1. `nvidia-smi` and `torch.cuda.is_available()` work inside WSL; unit tests pass in the WSL agent venv.
2. `reports/validation-asr-small-run1-beam5` exists, loads through `recognition.load_recognition`, and its
   transcripts equal the earlier small-run1 transcripts (or the differences are listed).
3. `configs/kernel_profiles/qwen35-rtx3060-nf4-v1.json` exists with the 6 pinned kernels.
4. The smoke run shows no profile errors; the baseline finishes 200/200 with a score, stop counts and latency recorded.
5. `git status` shows only new files (profile, issue-log edits); nothing committed.

## Critical files
`scripts/validation_run.sh`, `scripts/rental/capture_profile.py`, `requirements/agent-benchmark-linux-cu128.txt`,
`docker/requirements-asr.txt`, `codes/agent/prepare_asr.py`, `codes/agent/recognition.py` (`_custom_model`),
`training_code/asr_round2/compare_recognition.py`, `reports/asr/round2/validation_looks.json`,
`.runtime/wheelhouse/{wheels,dl.sh}`, `configs/release_agent_v1.json`.

---

## Result (Nov 14, 2026, executed)

Environment (all on D:, nothing large on C:): `.wslconfig` (memory 10 GB, swap 12 GB on D:, mirrored networking because the
default NAT had no IPv4 route with the WireGuard VPN active); `uv` 0.13.8 and standalone Python 3.12.16 in the WSL home (no sudo);
`.runtime/wsl-agent-venv` (torch 2.7.1+cu128, transformers 5.22.1, FLA 0.6.0, triton 3.3.1, bitsandbytes 0.50.2) and
`.runtime/wsl-asr-venv` (transformers 4.57.1), both installed offline from `.runtime/wheelhouse/wheels` with `UV_NO_CACHE=1`.
Unit tests in the agent venv: 538 of 545 pass; the 7 errors are `No module named 'scipy'` in the ASR augmentation tests and pass
in the ASR venv (30 of 30).

| Step | Result |
|---|---|
| Validation recognition in WSL (look 4, provenance re-run) | `reports/validation-asr-small-run1-beam5`, 200 samples, 651 clips, 12.5 min; raw WER 13.18%; 643/651 clips identical to the Windows run (8 differ by one word; `docs/asr_round2/WSL_parity.md`) |
| Kernel profile | `configs/kernel_profiles/qwen35-rtx3060-nf4-v1.json`, 6 kernels, NF4 (new file, uncommitted) |
| Smoke (3 cases) | ran end to end, profile recorded in the run manifest |
| **Release baseline** (`reports/policy-ab-v1/wsl3060-release-baseline`) | **local score 38.79**, state matches 98, fully correct 59, mean call F1 0.550, stops: finish 139, **deadline 43**, clarification 18; median latency 16.8 s, max 31.6 s; 450 predicted vs 443 gold calls; 10 guard blocks |

The 3060 stops at the 28 s deadline on 43 of 200 cases (the 5060 laptop: about 10), so this baseline sits below minhnk7's
40.45 for hardware reasons. It is the reference for A/B runs on this machine only.

### Run an A/B candidate on this machine

From PowerShell (never a bare `wsl` shell command; use a time-limited job). The helper converts the CRLF script to LF
(`core.autocrlf=true` in this checkout) and sets the kernel profile and interpreter:

```
wsl -d Ubuntu-22.04 -e bash /mnt/d/Code/ZaloAIChallenge/.runtime/wsl-setup/vrun.sh <run-name> [extra benchmark flags]
```

Close Docker Desktop and Ollama first (one GPU job at a time). The result is
`reports/policy-ab-v1/<run-name>{,-report}` and `error-analysis-<run-name>`; compare it only with
`wsl3060-release-baseline`. About 60 minutes per 200-case run.
