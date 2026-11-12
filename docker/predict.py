#!/usr/bin/env python3
"""DRAFT organizer entry point (see docker/README_DRAFT.md). Reads /data, writes /result/submission.jsonl.

Hyper-parameters are fixed here as defaults (the organizers do not take responsibility for later changes).
Environment overrides exist only so the same file can be tested on a development machine (ZAC_DATA, ZAC_RESULT, ...).
"""
import json
import os
import random
import sys
import time
from argparse import Namespace
from pathlib import Path

CODE = Path(os.environ.get("ZAC_CODE", Path(__file__).resolve().parent))
sys.path.insert(0, str(CODE))

SEED = 42
DATA = Path(os.environ.get("ZAC_DATA", "/data"))
RESULT = Path(os.environ.get("ZAC_RESULT", "/result"))
OUTPUT_NAME = os.environ.get("ZAC_OUTPUT_NAME", "submission.jsonl")
ASR_PYTHON = os.environ.get("ZAC_ASR_PYTHON", "/opt/venv-asr/bin/python")
ASR_MODEL_DIR = os.environ.get("ZAC_ASR_MODEL_DIR", str(CODE / "saved_models/asr"))
ASR_BEAMS = int(os.environ.get("ZAC_ASR_BEAMS", "5"))
BACKEND = os.environ.get("ZAC_BACKEND", "transformers")            # transformers = pinned Qwen3.5-4B (release)
OLLAMA_MODEL = os.environ.get("ZAC_OLLAMA_MODEL", "qwen3.5:4b")    # development testing only
AGENT_CONFIG = CODE / "configs/release_agent_v1.json"            # policies, flags and demonstrations (measured set)
LIMIT = int(os.environ.get("ZAC_LIMIT", "0"))                      # 0 = all samples (smoke tests only)


def seed_everything(seed=SEED):
    import numpy as np
    import torch
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_everything():
    """Step 2 of the notebook: load the ASR process and the agent LLM. Returns (asr, backend, seconds)."""
    from codes.agent.backend_select import select_backend
    from codes.agent.docker_predict import AsrClient
    started = time.perf_counter()
    command = [ASR_PYTHON, "-B", "-m", "codes.agent.asr_server", "--model-dir", ASR_MODEL_DIR, "--beams", str(ASR_BEAMS)]
    manifest = Path(ASR_MODEL_DIR) / "model_manifest.json"
    if manifest.is_file():
        command += ["--manifest", str(manifest)]
    asr = AsrClient(command, cwd=str(CODE))
    # kernel_warmup: the grader's GPU has no saved kernel profile; tune and pin the linear-attention kernels at load time
    # (neutral prompts, ~1 min) so Triton does not re-tune them for each new prompt length inside the timed samples.
    args = Namespace(backend=BACKEND, model="qwen3.5", ollama_url=None, ollama_model=OLLAMA_MODEL if BACKEND == "ollama" else None,
                     constrain_json=True, kernel_warmup=BACKEND == "transformers")
    backend = select_backend(args)
    return asr, backend, time.perf_counter() - started


def detect_split():
    """The mounted split (private_test at grading) and its own zaic_tools on the import path."""
    split = next(p.name for p in DATA.iterdir() if (p / f"{p.name}_tools_catalog.json").exists())
    sys.path.insert(0, str(DATA / split))                           # the split's own zaic_tools, never a copy in the image
    return split


def main():
    from codes.agent.docker_predict import predict
    from codes.agent.release_config import load_agent_settings
    seed_everything()
    split = detect_split()
    settings = load_agent_settings(AGENT_CONFIG, CODE)
    print("[predict] agent settings: " + json.dumps(settings.provenance), flush=True)
    asr, backend, load_seconds = load_everything()
    print(f"[predict] model load seconds: {load_seconds:.1f}", flush=True)
    try:
        summary = predict(DATA, split, RESULT / OUTPUT_NAME, asr=asr, backend=backend, settings=settings,
                          limit=LIMIT or None)
    finally:
        asr.close()
    print("[predict] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
