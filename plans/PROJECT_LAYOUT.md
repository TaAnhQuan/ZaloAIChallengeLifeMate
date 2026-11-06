# Project layout

Written November 5, 2026. Follows the layout proposed in `TEAMMATE_MVP.md`
("Suggested code and command interface"). Code lives under `codes/`.

| Path | Owner | Status | Purpose |
|---|---|---|---|
| `codes/zaic_asr/` | ASR | done | ASR **library**: `ASR`, `load_audio`, `audio_fingerprint`, `configure_determinism` |
| `codes/asr_tools/` | ASR | done | transcript export, audit, WER (never imported by the library) |
| `codes/demos/asr_agent/` | ASR | done | LangChain + local Qwen demo that exercises the ASR library (not the solution) |
| `codes/evaluation/replay.py` | shared | done | gold replay through the organizer's tools |
| `codes/evaluation/{matching,score,splits}.py` | agent member (you) | implemented; scorer locally approximate | train-only predicted-call scoring, audio-grouped frozen partitions and provenance |
| `codes/agent/` | agent member (you) | implemented; quality/timing gates open | Qwen backend, bounded controller, ASR worker, raw-audio runner, actual-result export; Docker pending |
| `configs/` | agent member (you) | development files present; release config planned | frozen 30-case development IDs and five training demonstrations; `mvp.json` pending |
| `splits/` | agent member (you) | frozen | 1,310 training-pool, 200 validation and 35 reserved development IDs with manifest |
| `Dockerfile` | agent teammate | planned | offline reproducible package |
| `tests/` | all | 217 pass, 1 optional skip | ASR/library/export/demo/replay, agent pipeline, bounded IPC, sample timing, repeatability probes, matcher/scorer and frozen splits |
| `plans/` | all | done | plans by area: `asr/`, `archive/`, plus `TEAMMATE_MVP.md` |
| `notebooks/` | ASR | done | exploration notebook |
| `requirements.txt`, `requirements/` | all | separate environments | upstream ASR/notebook/demo pins and separate agent benchmark pins; release locks pending |
| `data/`, `asr_output/`, `reports/`, `.runtime/` | generated | ignored | data, transcripts, reports, caches (paths unchanged) |

Test files are named after the package they cover. The loose `data_explore*.ipynb` files in the
repo root are left in place for now (they use root-relative paths).

Commands changed in this reorganization:

- `python -m codes.zaic_asr.history` -> `python -m codes.asr_tools.history`
- `python -m demos.asr_agent` -> `python -m codes.demos.asr_agent`
- `tests/test_history.py` -> `tests/test_asr_tools.py`, `tests/test_model.py` -> `tests/test_zaic_asr.py`,
  `tests/test_demo_tools.py` -> `tests/test_demo_asr_agent.py`
- plans moved into `plans/asr/` and `plans/archive/`

The complete 634-row public v1 draft already exists locally; accuracy and timing
remain unproven. The current next-work sequence and decisions are in
`agent/POST_ASR_UPDATE_PLAN.md`. Scoring/splits belong to the agent member under
this layout; the other member owns ASR internals and recognition handoff.
