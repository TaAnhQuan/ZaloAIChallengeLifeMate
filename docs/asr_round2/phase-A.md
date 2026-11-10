# Phase A: tuned model in the release path

- Runner: `infer.py --asr-model-dir --asr-beams --asr-model-manifest`. The folder is verified against a per-file sha256 manifest (file set, bytes, 241,734,912 parameters, base revision) before the worker starts, the worker's metadata is cross-checked afterwards, and any mismatch stops the run before an environment exists. Without the flags nothing changes. small-run1's manifest lives outside the folder so the 28.51 provenance stays valid.
- Parity (validation look 1): 651/651 clips identical to the earlier small-run1 beam-5 transcripts; raw WER 13.20%.
- Public test, Ollama `qwen3.5:4b`, `--dev-submission`: 634 rows, complete coverage, sha256 `588995013b968e59c2d7bd733468f5f013734ec7dcf5b1505cc2620658f94b07` (`reports/round2-runs/A4a-public-ollama-dev/submission.jsonl`). Terminations: finish 519, clarification 89, call_limit 20, execution_error 3, attempt_limit 3. ASR + agent median 6.0 s, max 19.3 s, all 634 within 30 s. Validated with the organizer's `--validate`. Not uploaded; the upload is yours.
- Pinned Qwen3.5-4B on this machine (Windows, RTX 3060): 32.6-74.5 s per sample, every sample hit the deadline (issue 14). Release risk, see the final report.
- Docker: draft in `docker/` (Ubuntu 24.04, CUDA 13.2 base, two venvs, offline, `/data` in, `/result` out). Dry-run build status is in the final report.
