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

from .backend_audit import autotuners, config_signature, digest_json


def runtime_scope(runtime):
    result = {k: v for k, v in runtime.items() if k != "environment"}
    result["environment"] = {k: v for k, v in runtime["environment"].items()
                             if k != "TRITON_CACHE_DIR"}
    return result


def capture(provenance, snapshot):
    audit = provenance["audit"]
    configs = {}
    for name, kernel in sorted(snapshot["kernels"].items()):
        # Use the first canonical key, including neutral warmup, regardless of
        # task accuracy. The selected tile is subsequently checked by pruning.
        entries = sorted(kernel["entries"], key=lambda e: json.dumps(e["key"], sort_keys=True))
        if entries:
            configs[name] = entries[0]["config"]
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


def check_coverage(names):
    """Reject an action if a newly encountered FLA kernel silently autotuned."""
    unexpected = [name for name, tuner in autotuners().items() if tuner.cache and name not in names]
    if unexpected:
        raise RuntimeError(f"unprofiled FLA kernels executed: {sorted(unexpected)}")
