# LifeMate: a Vietnamese voice agent that operates apps through tools

A speech-to-action system built for the Zalo AI Challenge 2026 (LifeMate track). It takes a spoken Vietnamese request, transcribes it,
lets a local LLM choose app tool calls, runs them against a simulated phone, and returns the calls and the final state hash.
It runs offline on one GPU, within 30 seconds per request.

```mermaid
flowchart LR
  A[Audio request + history] --> B[ASR<br/>PhoWhisper-small + LoRA]
  B --> C[Agent loop<br/>Qwen3.5-4B, JSON-constrained]
  C -->|proposed call| D[Controller<br/>guards and policies]
  D -->|validate, then call| E[Organizer ToolEnv]
  E -->|tool result| C
  E --> F[tool_calls + state_hash]
```

## Project structure

```text
codes/
  zaic_asr/             ASR library: model wrapper, audio, fingerprints, runtime
  asr_tools/            transcript export (history/final), WER and review reports
  agent/                agent loop, controller, policies, backends, Docker predict entry
  evaluation/           frozen splits, local scorer, error analysis, A/B tools, gold replay
  vi_text/              Vietnamese number and date parsing
  demos/                LangChain + local Qwen demo that exercises the ASR library
configs/                policies, release settings, kernel profiles, synthetic example demonstrations
splits/                 frozen ids: training pool, validation, reserved development
training_code/          ASR fine-tuning recipe and download URLs
docker/                 release image: Dockerfile, predict entry, notebook, pinned requirements
scripts/                release check, validation run, WSL/Docker setup helpers
tests/                  unit tests named after the package they cover; no dataset or model required
docs/                   architecture and ASR reports, reproduction guide, project structure
plans/                  engineering log: plans, A/B results and decisions, grouped by area
saved_models/           shipped weights and their manifest (weights are not committed)
asr_output/             generated ASR transcripts (not committed)
requirements/           pinned agent benchmark environment
```

## Quick start

The organizers' dataset is not included and may not be redistributed. Without it, the unit tests still run:

```bash
python -B -m unittest discover -s tests
```

To rebuild the files that depend on the dataset and to run the pipeline, see [`docs/REPRODUCE.md`](docs/REPRODUCE.md).
The ASR training recipe and model URLs are in [`training_code/README.md`](training_code/README.md).

## License

MIT for the code in this repository ([`LICENSE`](LICENSE)). Model weights (PhoWhisper, Qwen3.5) and the challenge data have their own terms.
