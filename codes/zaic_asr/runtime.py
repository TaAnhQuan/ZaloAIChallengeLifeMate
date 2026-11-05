"""Process-wide reproducibility switch. Call it explicitly; `ASR()` never changes global state on its own."""
from __future__ import annotations

import os
import random

_seed: int | None = None


def configure_determinism(seed: int = 0) -> None:
    """Seed Python/NumPy/PyTorch and force deterministic kernels.

    This affects the whole process, including any LLM that shares it (some ops raise or run slower under
    `torch.use_deterministic_algorithms`), so the host application decides when to call it. Call it before the
    first CUDA operation.
    """
    global _seed
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    _seed = seed


def determinism_seed() -> int | None:
    """Seed passed to the last `configure_determinism` call, or None if it was never called."""
    return _seed
