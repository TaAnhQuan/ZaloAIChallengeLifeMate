# Project structure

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
docs/                   architecture and ASR reports, reproduction guide
plans/                  engineering log: plans, A/B results and decisions, grouped by area
saved_models/           shipped weights and their manifest (weights are not committed)
asr_output/             generated ASR transcripts (not committed)
requirements/           pinned agent benchmark environment
requirements.txt        pinned dependencies
pyproject.toml          package metadata and optional dependency ranges
data/                   organizer dataset (not part of this repository; never committed)
```
