# Reproducing the results

The Zalo AI Challenge dataset (audio, labels, simulated environments, `zaic_tools`) belongs to the organizers and is **not** in this
repository. Register for the challenge to obtain it, unpack it as `data/` at the repository root, and never commit it.
Files that contain dataset content were removed from this repository and are rebuilt locally; they are git-ignored.

## 1. Environments

Python 3.10+ (3.12 recommended). The ASR and the agent use different Transformers versions and need separate environments
(ASR 4.57.1, agent 5.22.1; pins in `requirements.txt`, `docker/requirements-asr.txt`, `docker/requirements-agent.txt`).
Models: tuned PhoWhisper-small (URL and revision in [`training_code/README.md`](../training_code/README.md)) and
`Qwen/Qwen3.5-4B` at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.

## 2. Files rebuilt from the organizer data

| File (git-ignored) | Command |
|---|---|
| `asr_output/train_final*.jsonl`, `asr_output/*history*.jsonl` (ASR transcripts) | `python -m codes.asr_tools.history --kind final --split train ...` (see [`codes/asr_tools/README.md`](../codes/asr_tools/README.md)) |
| `configs/agent_demonstration_bank_v1.json` (retrieval bank from the training pool) | `python -B -m codes.agent.demo_retrieval --prepare --output configs/agent_demonstration_bank_v1.json` |
| `configs/agent_demonstrations_v1.json` (5 static examples) | `python -B -m codes.agent.demonstrations --prepare --source-ids train_0509 train_0042 train_0030 train_0440 train_0036 --output configs/agent_demonstrations_v1.json` |

`configs/release_agent_v1.json` (the release settings) points at the bank, so build it before running the release path.

## 3. Without the data

`configs/examples/demonstrations_example.json` holds three invented demonstrations in the real schema. The unit tests use it, and the
tests that need the real files skip themselves when they are missing:

```bash
python -B -m unittest discover -s tests
```

## 4. Organizer documents

The organizer's Docker guide, portal rules and dataset README are not hosted here. Several plans in `plans/` refer to them by name.
