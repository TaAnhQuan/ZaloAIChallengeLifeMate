"""Opt-in runtime fingerprints. No data labels, environment reads or decisions."""
from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import sys
import time


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def tensor_digest(tensor, torch, *, chunk_bytes=1024 * 1024):
    """Hash actual storage values, including BF16/packed NF4, with bounded copies."""
    digest = hashlib.sha256()
    metadata = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    value = tensor.detach()
    if not value.is_contiguous():
        value = value.cpu().contiguous()
    flat = value.reshape(-1)
    step = max(1, chunk_bytes // value.element_size())
    for start in range(0, flat.numel(), step):
        chunk = flat[start:start + step].cpu().contiguous().view(torch.uint8)
        digest.update(chunk.numpy().tobytes())
    return {**metadata, "sha256": digest.hexdigest(), "bytes": value.numel() * value.element_size()}


def state_digest(state, torch):
    """Include quantization scales/metadata as well as packed parameter tensors."""
    started = time.monotonic()
    tensors = {name: tensor_digest(value, torch) for name, value in sorted(state.items())}
    return {"sha256": digest_json(tensors), "tensors": tensors,
            "bytes": sum(t["bytes"] for t in tensors.values()), "seconds": time.monotonic() - started}


def plain(value):
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    return {"type": type(value).__module__ + "." + type(value).__qualname__, "value": str(value)}


def config_signature(config):
    hook = config.pre_hook
    return {"options": plain(config.all_kwargs()),
            "pre_hook": (getattr(hook, "__module__", type(hook).__module__) + "." +
                         getattr(hook, "__qualname__", type(hook).__qualname__)) if hook is not None else None}


def autotuners():
    """Discover loaded Triton tuners without importing unused kernels or tuning."""
    from triton.runtime.autotuner import Autotuner
    result, seen = {}, set()
    for module_name, module in sorted(list(sys.modules.items())):
        if module is None or not module_name.startswith("fla."):
            continue
        for value in list(vars(module).values()):
            for _ in range(6):
                if isinstance(value, Autotuner):
                    if id(value) not in seen:
                        seen.add(id(value))
                        base = value.base_fn
                        result[base.__module__ + "." + base.__name__] = value
                    break
                if not type(value).__module__.startswith("triton."):
                    break
                value = getattr(value, "fn", None)
                if value is None:
                    break
    return result


def kernel_state():
    kernels = {}
    for name, tuner in sorted(autotuners().items()):
        entries = [{"key": plain(key), "config": config_signature(config)}
                   for key, config in tuner.cache.items()]
        entries.sort(key=lambda entry: json.dumps(entry["key"], sort_keys=True))
        if entries:
            kernels[name] = {"entries": entries}
        fixed = getattr(tuner, "_lifemate_fixed_config", None)
        if fixed is not None and getattr(tuner, "best_config", None) is not None:
            kernels[name] = {"entries": [{"key": ["fixed-for-runtime-scope"],
                                         "config": config_signature(fixed)}]}
    return {"sha256": digest_json(kernels), "kernels": kernels}


def runtime_flags(torch):
    packages = {}
    for name in ("torch", "transformers", "bitsandbytes", "triton", "flash-linear-attention", "fla-core"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"packages": packages, "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()), "cuda": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "environment": {name: os.environ.get(name) for name in ("CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED",
            "FLA_CACHE_MODE", "FLA_CACHE_RESULTS", "FLA_CONFIG_DIR", "TRITON_CACHE_DIR")}}
