# Project layout

Written November 5, 2026. Follows the layout proposed in `TEAMMATE_MVP.md`
("Suggested code and command interface"). Code lives under `codes/`.

| Path | Owner | Status | Purpose |
|---|---|---|---|
| `codes/zaic_asr/` | ASR | done | ASR **library**: `ASR`, `load_audio`, `audio_fingerprint`, `configure_determinism` |
| `codes/asr_tools/` | ASR | done | transcript export, audit, WER (never imported by the library) |
| `codes/demos/asr_agent/` | ASR | done | LangChain + local Qwen demo that exercises the ASR library (not the solution) |
| `codes/evaluation/replay.py` | shared | done | gold replay through the organizer's tools |
| `codes/evaluation/{matching,score,splits}.py` | agent teammate | planned | predicted-call scorer and frozen split |
| `codes/agent/` | agent teammate | planned | LLM agent, submission export, trace, Docker entrypoint |
| `configs/mvp.json` | agent teammate | planned | model, revisions, budgets, deadline (`configs/` is empty today) |
| `splits/{train_ids,val_ids}.json` | agent teammate | planned | frozen train/validation IDs |
| `Dockerfile` | agent teammate | planned | offline reproducible package |
| `tests/` | all | done | `test_zaic_asr.py`, `test_asr_tools.py`, `test_demo_asr_agent.py`, `test_replay.py`; planned `test_agent.py`, `test_matching.py`, `test_submission.py` |
| `plans/` | all | done | plans by area: `asr/`, `archive/`, plus `TEAMMATE_MVP.md` |
| `notebooks/` | ASR | done | exploration notebook |
| `requirements/` | all | done | dependency snapshots |
| `data/`, `asr_output/`, `reports/`, `.runtime/` | generated | ignored | data, transcripts, reports, caches (paths unchanged) |

Test files are named after the package they cover. The loose `data_explore*.ipynb` files in the
repo root are left in place for now (they use root-relative paths).

Commands changed in this reorganization:

- `python -m codes.zaic_asr.history` -> `python -m codes.asr_tools.history`
- `python -m demos.asr_agent` -> `python -m codes.demos.asr_agent`
- `tests/test_history.py` -> `tests/test_asr_tools.py`, `tests/test_model.py` -> `tests/test_zaic_asr.py`,
  `tests/test_demo_tools.py` -> `tests/test_demo_asr_agent.py`
- plans moved into `plans/asr/` and `plans/archive/`
