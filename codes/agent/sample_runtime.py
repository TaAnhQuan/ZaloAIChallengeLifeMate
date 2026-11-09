"""One timed raw-audio sample; the coordinator alone owns the organizer session."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path, PurePosixPath
import re
import time

from .audio_inputs import recognized_request, sha
from .runner import ExecutionResult, Limits, run_sample


@dataclass(frozen=True)
class SampleBudget:
    seconds: float = 30
    reserve_seconds: float = 2
    asr_seconds: float = 8

    def __post_init__(self):
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
               for v in (self.seconds, self.reserve_seconds, self.asr_seconds)):
            raise ValueError("budget values must be positive and finite")
        if self.reserve_seconds >= self.seconds:
            raise ValueError("reserve must be smaller than the total budget")


def audio_path(data_root, split, relative):
    """Generic mounted-split resolution, including private_test; audio only."""
    if not isinstance(split, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", split):
        raise ValueError("invalid split")
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("invalid audio path")
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "audio" or path.suffix.lower() != ".wav":
        raise ValueError("expected relative audio/*.wav")
    root = Path(data_root).resolve()
    base = (root / split).resolve()
    audio = (base / "audio").resolve()
    resolved = (base / path).resolve()
    if not base.is_relative_to(root) or not audio.is_relative_to(base) or not resolved.is_relative_to(audio):
        raise ValueError("audio path escapes mounted split")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def audio_job(record, *, data_root, split):
    clips = [{"kind": "request", "turn_index": None, "audio": record["audio"]}]
    for index, turn in enumerate(record["history"]):
        if turn["role"] == "user":
            clips.append({"kind": "history", "turn_index": index, "audio": turn["audio"]})
        elif turn["role"] != "assistant":
            raise ValueError("unsupported history role")
    for clip in clips:
        clip["audio_sha256"] = sha(audio_path(data_root, split, clip["audio"]))
    return {"id": record["id"], "clips": clips}


def recognize_job(job, *, recognizer, data_root, split, batch_size, synchronize=lambda: None):
    paths = [audio_path(data_root, split, c["audio"]) for c in job["clips"]]
    if any(sha(p) != c["audio_sha256"] for p, c in zip(paths, job["clips"])):
        raise ValueError("audio changed after job creation")
    synchronize()
    started = time.monotonic()
    texts = recognizer.transcribe_many(paths, batch_size=min(len(paths), batch_size))
    synchronize()
    if len(texts) != len(paths) or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("missing recognition; no fallback")
    return {"id": job["id"], "clips": [{**c, "text": t} for c, t in zip(job["clips"], texts)],
            "asr_seconds": time.monotonic() - started, "peak_allocated_gib": None}


@dataclass
class TimedSample:
    result: ExecutionResult
    time_ms: int
    recognition: dict | None
    timing: dict

    @property
    def row(self):
        return {**self.result.submission, "time": self.time_ms} if self.result.submission else None


def run_audio_sample(record, *, catalog, data_root, split, env_factory, asr_client, backend,
                     budget=SampleBudget(), limits=Limits(), mode="sample", guard_mode="enforce",
                     demonstrations=None, clock=time.monotonic, argument_policy=None,
                     clarification_policy=None):
    """Start before WAV reads; never retry inference or recreate the environment.

    ``legacy`` is a diagnostic control: the same pipeline grants the agent its
    old independent cap after ASR. ``sample`` uses the remaining shared budget.
    Model waits are bounded by ProcessClient; organizer tools/path IO/snapshots
    remain synchronous and overruns are reported rather than hidden.
    """
    if mode not in ("sample", "legacy"):
        raise ValueError("unknown budget mode")
    started = clock()
    action_deadline = started + budget.seconds - budget.reserve_seconds
    env, recognition, result = None, None, None
    phase, phase_seconds = "environment", {}
    phase_started = started
    try:
        env = env_factory()
        phase_seconds[phase] = clock() - phase_started
        phase, phase_started = "audio_preparation", clock()
        job = audio_job(record, data_root=data_root, split=split)
        phase_seconds[phase] = clock() - phase_started
        phase, phase_started = "asr", clock()
        asr_deadline = min(started + budget.asr_seconds, action_deadline)
        if clock() >= asr_deadline:
            raise TimeoutError("ASR budget exhausted before recognition")
        recognition = asr_client.request({"op": "recognize", "job": job,
            "data_root": str(Path(data_root).resolve()), "split": split}, deadline=asr_deadline)
        phase_seconds[phase] = clock() - phase_started
        phase, phase_started = "request_preparation", clock()
        request = recognized_request(record, job, recognition, catalog=catalog)
        phase_seconds[phase] = clock() - phase_started
        phase, phase_started = "agent", clock()
        result = run_sample(record["id"], request, env_factory=lambda: env, backend=backend,
            limits=limits, absolute_deadline=action_deadline if mode == "sample" else None,
            guard_mode=guard_mode, demonstrations=demonstrations, clock=clock,
            argument_policy=argument_policy, clarification_policy=clarification_policy)
        phase_seconds[phase] = clock() - phase_started
    except Exception as exc:
        phase_seconds[phase] = clock() - phase_started
        submission, reason = None, phase + ("_deadline" if isinstance(exc, TimeoutError) else "_error")
        error = {"type": type(exc).__name__, "message": str(exc)}
        if env is not None:
            try:
                submission = json.loads(json.dumps({"id": record["id"], "tool_calls": env.get_tool_calls(),
                    "state_hash": env.get_state_hash()}, allow_nan=False))
            except Exception as snapshot_exc:
                reason = "snapshot_error"
                error = {"type": type(snapshot_exc).__name__, "message": str(snapshot_exc)}
        result = ExecutionResult(submission, "failed", reason, 0, 0,
            [{"event": "pre_agent_failure", "phase": phase, "error": error}], asdict(limits),
            getattr(backend, "is_production", False) is True, error)
    # Include request construction and snapshot/JSON preparation, matching the
    # organizer's timer ending before its outer JSONL write. Reserve covers tail.
    json.dumps(result.submission, ensure_ascii=False, allow_nan=False)
    elapsed = clock() - started
    timing = {"elapsed_seconds": elapsed, "phases": phase_seconds, "budget": asdict(budget),
              "mode": mode, "within_budget": elapsed <= budget.seconds,
              "scope": "before WAV reads through actual snapshot and JSON preparation; warm models"}
    return TimedSample(result, math.ceil(elapsed * 1000), recognition, timing)
