"""Opt-in, hardware-scoped FLA inference configs captured without task labels.

Triton 3.3.1 re-benchmarks each process. A single existing candidate bypasses
timing-based selection. Keep its hooks and check geometry pruning on every call.
Never edit installed packages or select a profile from task outcomes.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import re
import time

from .backend_audit import autotuners, config_signature, digest_json, kernel_state

# Neutral warm-up text (no task data or labels), short and typical prompt lengths, so the prefill kernels all run.
WARMUP_FILLER = "Đây là đoạn văn bản khởi động, không chứa dữ liệu của bài toán. "
WARMUP_REPEATS = (20, 400)  # roughly 340 and 6,400 prompt tokens


def runtime_scope(runtime):
    result = {k: v for k, v in runtime.items() if k != "environment"}
    result["environment"] = {k: v for k, v in runtime["environment"].items()
                             if k != "TRITON_CACHE_DIR"}
    return result


def first_configs(snapshot):
    """Selection rule shared by saved profiles and the warm-up: per kernel, the config tuned for the first canonical key.

    Never chosen by task accuracy. The selected tile is subsequently checked by pruning.
    """
    configs = {}
    for name, kernel in sorted(snapshot["kernels"].items()):
        entries = sorted(kernel["entries"], key=lambda e: json.dumps(e["key"], sort_keys=True))
        if entries:
            configs[name] = entries[0]["config"]
    return configs


def capture(provenance, snapshot):
    audit = provenance["audit"]
    configs = first_configs(snapshot)
    if not configs:
        raise ValueError("no observed kernel configurations")
    return {"version": 1, "purpose": "experimental fixed inference kernels; not a task prediction cache",
        "selection": "first audited boot, first canonical key; no label or quality selection",
        "model_id": provenance["model_id"], "revision": provenance["revision"],
        "state_sha256": audit["state"]["sha256"],
        "model_config_sha256": audit["model_config_sha256"],
        "generation_config_sha256": audit["generation_config_sha256"],
        "runtime": runtime_scope(audit["runtime"]), "kernels": configs}


def validate(profile, provenance):
    audit = provenance["audit"]
    if profile["version"] != 1:
        raise ValueError("unsupported kernel profile version")
    actual = {"model_id": provenance["model_id"], "revision": provenance["revision"],
        "state_sha256": audit["state"]["sha256"],
        "model_config_sha256": audit["model_config_sha256"],
        "generation_config_sha256": audit["generation_config_sha256"],
        "runtime": runtime_scope(audit["runtime"])}
    if any(profile[k] != v for k, v in actual.items()):
        raise ValueError("kernel profile does not match loaded weights, model or runtime hardware/settings")
    if actual["runtime"]["packages"]["triton"] != "3.3.1":
        raise ValueError("kernel pinning implementation requires audited Triton 3.3.1")
    env = actual["runtime"]["environment"]
    if env.get("FLA_CACHE_MODE") not in (None, "disabled") or env.get("FLA_CONFIG_DIR"):
        raise ValueError("fixed profiles require disabled FLA file-cache overrides")


def pin(tuner, signature):
    if getattr(tuner, "_lifemate_fixed_config", None) is not None:
        raise ValueError("kernel already pinned")
    matches = [config for config in tuner.configs if config_signature(config) == signature]
    if len(matches) != 1:
        raise ValueError("captured kernel candidate missing or ambiguous")
    config = matches[0]
    original_run = tuner.run

    def run(*args, **kwargs):
        if tuner.early_config_prune is not None:
            allowed = tuner.early_config_prune([config], dict(zip(tuner.arg_names, args)), **kwargs)
            if not any(candidate is config for candidate in allowed):
                raise ValueError("fixed kernel rejected for input geometry; regenerate profile")
        return original_run(*args, **kwargs)

    tuner.configs = [config]
    tuner.cache.clear()
    tuner.run = run
    tuner._lifemate_fixed_config = config


def apply(path, provenance):
    profile = json.loads(Path(path).read_text())
    validate(profile, provenance)
    names = profile["kernels"]
    for name in names:
        if not re.fullmatch(r"fla\.(ops|modules)\.[A-Za-z0-9_.]+", name):
            raise ValueError("invalid kernel module in profile")
        importlib.import_module(name.rsplit(".", 1)[0])
    tuners = autotuners()
    # Validate all candidates before mutating any tuner.
    for name, signature in names.items():
        if name not in tuners or sum(config_signature(c) == signature for c in tuners[name].configs) != 1:
            raise ValueError(f"kernel candidate unavailable: {name}")
    for name, signature in names.items():
        pin(tuners[name], signature)
    return {"sha256": digest_json(profile), "kernels": sorted(names), "scope": "hardware and loaded state locked"}


def warm_up(backend):
    """Run the neutral warm-up prompts so Triton tunes the FLA kernels for this GPU. Returns their generation records."""
    offset = len(backend.generations)
    for repeats in WARMUP_REPEATS:
        messages = [{"role": "user", "content": WARMUP_FILLER * repeats + "Trả lời: OK"}]
        try:
            backend.generate(messages, max_new_tokens=4, deadline=time.monotonic() + 600)
        except RuntimeError as error:  # the token cap is expected; the kernels have already run
            if "token limit" not in str(error):
                raise
    records = backend.generations[offset:]
    del backend.generations[offset:]  # warm-up is not part of any sample
    return records


def pin_tuned(exclude=()):
    """Pin every FLA kernel that has tuned but is not pinned yet, by `first_configs`. Returns the pinned names."""
    tuners = {name: tuner for name, tuner in autotuners().items()
              if name not in exclude and getattr(tuner, "_lifemate_fixed_config", None) is None}
    configs = first_configs(kernel_state())
    pinned = []
    for name, signature in configs.items():
        if name in tuners:
            pin(tuners[name], signature)
            pinned.append(name)
    return pinned


def pin_from_warmup(backend):
    """Tune the kernels on this GPU with a neutral warm-up, then pin them, as a saved profile would.

    For a GPU without a saved profile (the grader's): without pinning, Triton re-benchmarks the kernels for every new
    input shape during the run, which cost seconds per step on a rented RTX 3090. Configs come from timing on this
    boot, so they can differ between boots; outputs are repeatable within a run.
    Never fatal: with no Triton kernels (FLA fell back to its PyTorch reference code, e.g. no C compiler for Triton) it
    warns and returns an empty record, since a crash here would lose every sample.
    """
    started = time.monotonic()
    records = warm_up(backend)
    kernels = pin_tuned()
    if not kernels:
        print("WARNING: kernel warm-up observed no FLA Triton kernels; linear attention runs the slow PyTorch reference "
              "path (check that Triton can compile: C compiler, libcuda)", flush=True)
    configs = {name: config_signature(autotuners()[name]._lifemate_fixed_config) for name in kernels}
    return {"sha256": digest_json(configs), "kernels": sorted(kernels), "configs": configs,
            "scope": "pinned from a neutral warm-up on this GPU and boot",
            "warmup_input_tokens": [r["input_tokens"] for r in records],
            "warmup_seconds": time.monotonic() - started, "late_pinned": []}


def check_coverage(names):
    """Reject an action if a newly encountered FLA kernel silently autotuned."""
    unexpected = [name for name, tuner in autotuners().items() if tuner.cache and name not in names]
    if unexpected:
        raise RuntimeError(f"unprofiled FLA kernels executed: {sorted(unexpected)}")
