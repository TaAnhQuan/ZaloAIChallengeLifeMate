"""Per-sample prediction loop for the organizer's Docker entry point (DRAFT; see docker/).

Unlike `infer.py` (ASR for all samples, then the agent), the grader times each sample end to end, from before the audio
is read to the finished result, and wants a `time` field in milliseconds. This loop therefore keeps one persistent ASR
process (`asr_server`, loaded once) and, per sample: hashes and reads the audio, transcribes it, builds the request,
runs the agent on ONE ToolEnv, and writes {"id", "tool_calls", "state_hash", "time"}. The agent's time limit for the
sample is what remains of the 28 s budget after ASR; with less than MIN_AGENT_SECONDS left the agent is skipped (a sample
over 30 s scores 0, so the untouched-environment row is never worse). If a sample fails, a row with no executed calls is written from an
untouched environment (the only case where a second ToolEnv is created) so the output always covers every sample.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

from .audio_inputs import make_audio_jobs, recognized_request, resolve_audio
from .demonstrations import load_demonstrations
from .release_config import AgentSettings
from .runner import Limits, run_sample
from .runtime import load_runtime

TOTAL_BUDGET_SECONDS = 28.0
MIN_AGENT_SECONDS = 1.0     # below this, skip the agent rather than overrun 30 s (was a 5 s floor until Nov 13)


class NoAgentTime(Exception):
    """ASR left less than MIN_AGENT_SECONDS of the sample budget."""


class AsrClient:
    """Talks to `codes.agent.asr_server` over JSON lines."""

    def __init__(self, command: list[str], *, cwd=None, env=None):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                                        bufsize=1, cwd=cwd, env=env)
        self.ready = self._read()
        if self.ready.get("event") != "ready":
            raise RuntimeError(f"ASR server did not start: {self.ready}")

    def _read(self) -> dict:
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("ASR server stopped unexpectedly")
        return json.loads(line)

    def transcribe(self, paths) -> tuple[list[str], float]:
        self.process.stdin.write(json.dumps({"op": "transcribe", "paths": [str(p) for p in paths]}) + "\n")
        self.process.stdin.flush()
        reply = self._read()
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "ASR failure"))
        return reply["texts"], reply["seconds"]

    def close(self) -> None:
        try:
            self.process.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()


def read_split(data_root: Path, split: str):
    source = Path(data_root) / split / f"{split}.jsonl"
    records = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    ids = [r["id"] for r in records]
    if not records or len(set(ids)) != len(ids):
        raise ValueError("test cases must be nonempty with unique ids")
    catalog = json.loads((Path(data_root) / split / f"{split}_tools_catalog.json").read_text(encoding="utf-8"))
    return records, catalog


def predict_sample(record, *, data_root, split, catalog, asr, backend, runtime, limits, guard_mode, demonstrations,
                   clock=time.perf_counter, number_hints=False, run_options=None) -> dict:
    """One sample, end to end. Returns the output row including `time` (ms) and `status`."""
    t1 = clock()
    sid = record["id"]
    status, submission = "ok", None
    try:
        job = make_audio_jobs([record], data_root=data_root, split=split)[0]
        paths = [resolve_audio(data_root, split, clip["audio"]) for clip in job["clips"]]
        texts, asr_seconds = asr.transcribe(paths)
        row = {"id": sid, "clips": [{**clip, "text": text} for clip, text in zip(job["clips"], texts)],
               "asr_seconds": asr_seconds, "peak_allocated_gib": None}
        request = recognized_request(record, job, row, catalog=catalog)
        budget = limits.seconds - (clock() - t1)
        if budget < MIN_AGENT_SECONDS:
            raise NoAgentTime()
        result = run_sample(sid, request, backend=backend,
                            env_factory=lambda: runtime.ToolEnv(split, sid, root=data_root),
                            limits=replace(limits, seconds=budget), guard_mode=guard_mode,
                            demonstrations=demonstrations, release=backend.is_production,
                            **(run_options if run_options is not None else {"number_hints": number_hints}))
        submission, status = result.submission, result.termination_reason
    except NoAgentTime:                                 # ASR used the budget: no agent turn, untouched-environment row
        status = "no_agent_time"
    except Exception as exc:                            # never lose a sample: fall back to "no executed calls"
        status = f"error:{type(exc).__name__}: {exc}"[:300]   # the message goes to the per-sample log line
    if submission is None:
        env = runtime.ToolEnv(split, sid, root=data_root)
        submission = {"id": sid, "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
        status = status if status.startswith("error") else "fallback_" + status
    return {"id": sid, "tool_calls": submission["tool_calls"], "state_hash": submission["state_hash"],
            "time": int((clock() - t1) * 1000), "status": status}


def predict(data_root, split, output_path, *, asr, backend, limits=None, guard_mode="enforce", demonstrations_path=None,
            runtime=None, clock=time.perf_counter, log=print, limit=None, settings: AgentSettings | None = None) -> dict:
    """Run every test case (or the first `limit`, smoke tests only) and write `output_path`, one flushed row per sample.

    `settings` (from `configs/release_agent_v1.json`) replaces `guard_mode` and `demonstrations_path` and adds the
    measured agent policies and flags.
    """
    if settings is not None:
        guard_mode, demonstrations_path = settings.guard_mode, settings.demonstrations
    data_root = Path(data_root)
    limits = limits or Limits(seconds=TOTAL_BUDGET_SECONDS)
    records, catalog = read_split(data_root, split)
    if limit:
        records = records[:limit]
    demonstrations = (load_demonstrations(demonstrations_path, excluded_ids=[r["id"] for r in records],
                                          dataset_sha256=None, catalog_sha256=None) if demonstrations_path else None)
    runtime = runtime or load_runtime(data_root, split)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    times, statuses = [], []
    started = clock()
    with output_path.open("w", encoding="utf-8") as sink:
        for index, record in enumerate(records, 1):
            row = predict_sample(record, data_root=data_root, split=split, catalog=catalog, asr=asr, backend=backend,
                                 runtime=runtime, limits=limits, guard_mode=guard_mode, demonstrations=demonstrations,
                                 clock=clock, run_options=settings.run_options() if settings is not None else None)
            statuses.append(row.pop("status"))
            times.append(row["time"])
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            log(f"[{index}/{len(records)}] {row['id']}: {row['time']} ms ({statuses[-1]})")
    return {"samples": len(records), "predict_seconds": clock() - started, "mean_ms": sum(times) / len(times),
            "max_ms": max(times), "over_30s": sum(t > 30000 for t in times),
            "errors": sum(s.startswith("error") for s in statuses), "output": str(output_path)}
