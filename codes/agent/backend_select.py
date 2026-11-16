"""Pick the agent LLM: a local Ollama model if present, else the pinned runtime (Hugging Face cache) model.

Order everywhere the agent loads a model (benchmark.py and infer.py):
1. a matching model in the local machine's Ollama -> use it (development only, never a release backend);
2. else the pinned Transformers snapshot in `.runtime/huggingface` -> use it, after checking it is complete;
3. else stop with a clear message, before any slow work.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

from .ollama_backend import LLM_LIMIT_BILLIONS, OllamaBackend, list_models, normalize_url, parameter_billions


ROOT = Path(__file__).resolve().parents[2]
BACKENDS = ("auto", "ollama", "transformers")
# Ollama tags to look for, in order, for each benchmark model name.
OLLAMA_CANDIDATES = {
    "gemma4": ("gemma4:e4b",),        # comment this line out to stop preferring gemma4:e4b everywhere
    "qwen3.5": ("qwen3.5:4b", "qwen3.5:9b"),
    "qwen3": ("qwen3:4b-instruct-2507", "qwen3:4b-instruct", "qwen3:4b"),
}
# Tried FIRST for every --model (before OLLAMA_CANDIDATES[model] and before the Hugging Face runtime model).
# Derived from the "gemma4" row above, so commenting that row out switches the preference off.
PREFERRED_LOCAL_TAGS = OLLAMA_CANDIDATES.get("gemma4", ())


def add_backend_arguments(parser):
    parser.add_argument("--backend", choices=BACKENDS, default="auto",
                        help="auto: use a matching local Ollama model if one exists, else the pinned "
                             "Transformers model from .runtime (default); ollama: require Ollama; "
                             "transformers: always use the pinned runtime model")
    parser.add_argument("--ollama-url", default=None, help="default: $OLLAMA_HOST or http://127.0.0.1:11434")
    parser.add_argument("--ollama-model", default=None, help="exact Ollama tag to use instead of the defaults")


def find_ollama_model(model: str, models: dict, wanted: str | None = None):
    """(tag, entry) of the first available candidate, or None."""
    # an explicit --ollama-model never silently falls back to another model
    candidates = (wanted,) if wanted else (*PREFERRED_LOCAL_TAGS, *OLLAMA_CANDIDATES.get(model, ()))
    for tag in candidates:
        for name in (tag, f"{tag}:latest") if ":" not in tag else (tag,):
            if name in models:
                return name, models[name]
    return None


def _hf_hub_dir() -> Path:
    return Path(os.environ.get("HF_HOME") or ROOT / ".runtime/huggingface") / "hub"


def runtime_snapshot_status(model: str):
    """(complete, missing) for the pinned Hugging Face snapshot of `model`; filesystem only, no network or torch."""
    from .backend import MODELS
    repo, revision = MODELS[model]
    root = _hf_hub_dir() / ("models--" + repo.replace("/", "--"))
    snapshot = root / "snapshots" / revision
    if not snapshot.is_dir():
        return False, [f"snapshot {revision[:8]} (nothing downloaded for {repo})"]
    missing = [name for name in ("config.json", "tokenizer_config.json") if not (snapshot / name).exists()]
    if not any((snapshot / name).exists() for name in ("tokenizer.json", "vocab.json")):
        missing.append("tokenizer.json")
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        try:
            shards = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        except (OSError, ValueError, KeyError):
            return False, missing + ["model.safetensors.index.json (unreadable)"]
        missing += [name for name in shards if not (snapshot / name).exists()]
    elif not (snapshot / "model.safetensors").exists():
        missing.append("model.safetensors")
    return not missing, missing


def download_hint(model: str) -> str:
    from .backend import MODELS
    repo, revision = MODELS[model]
    return ("Download it once (a mirror such as https://hf-mirror.com helps in China):\n"
            "  $env:HF_ENDPOINT='https://hf-mirror.com'; $env:HF_HUB_OFFLINE='0'; $env:HF_HOME='<repo>\\.runtime\\huggingface'\n"
            f"  <agent python> -c \"from huggingface_hub import snapshot_download as s; s('{repo}', revision='{revision}')\"")


@dataclass
class BackendChoice:
    kind: str                      # "ollama" or "transformers"
    tag: str | None = None
    info: dict = field(default_factory=dict)
    url: str | None = None


def choose_backend(args, *, check_runtime=True, announce=print) -> BackendChoice:
    """Decide which backend `args` selects, validating it cheaply. Raises SystemExit with a clear message."""
    def runtime():
        if check_runtime:
            complete, missing = runtime_snapshot_status(args.model)
            if not complete:
                raise SystemExit(f"The pinned runtime model for {args.model} is incomplete in {_hf_hub_dir()}: "
                                 f"missing {', '.join(missing)}.\n{download_hint(args.model)}")
        announce("Backend: pinned Transformers model from .runtime (release-eligible)")
        return BackendChoice("transformers")

    if args.backend == "transformers":
        return runtime()
    url = normalize_url(args.ollama_url or os.environ.get("OLLAMA_HOST"))
    models = list_models(url)
    found = None if models is None else find_ollama_model(args.model, models, args.ollama_model)
    if found is None:
        if args.backend == "ollama" or args.ollama_model:
            reason = (f"Ollama is not reachable at {url}" if models is None else
                      f"Ollama at {url} has none of "
                      f"{[args.ollama_model] if args.ollama_model else [*OLLAMA_CANDIDATES.get(args.model, ())]}"
                      f" (available: {', '.join(models) or 'none'})")
            raise SystemExit(f"{reason}. Start Ollama / pull the model, or use --backend transformers.")
        announce(f"No matching local Ollama model at {url}; using the runtime model.")
        return runtime()
    tag, info = found
    size = info.get("details", {}).get("parameter_size")
    billions = parameter_billions(size)
    announce(f"Backend: Ollama model {tag} ({size}) at {url} -- DEVELOPMENT ONLY: not the pinned runtime model; "
             "scores are not comparable with Transformers runs")
    if billions is not None and billions >= LLM_LIMIT_BILLIONS:
        announce(f"WARNING: {tag} has {size} parameters, above the competition's {LLM_LIMIT_BILLIONS:g}B LLM limit")
    return BackendChoice("ollama", tag, info, url)


def preflight_backend(args, *, announce=print) -> BackendChoice:
    """Same decision as `select_backend` without loading anything; call it before slow stages."""
    return choose_backend(args, announce=announce)


def build_backend(args, choice: BackendChoice, *, transformers_factory=None):
    kernel_profile = getattr(args, "kernel_profile", None)
    kernel_warmup = getattr(args, "kernel_warmup", False)
    if choice.kind == "ollama":
        if kernel_profile is not None or kernel_warmup:
            raise ValueError("--kernel-profile / --kernel-warmup apply only to the pinned Transformers backend, not Ollama")
        if getattr(args, "prefix_cache", False):
            raise ValueError("--prefix-cache applies only to the pinned Transformers backend, not Ollama")
        return OllamaBackend(choice.tag, url=choice.url, info=choice.info, constrain_json=args.constrain_json)
    if transformers_factory is not None:
        return transformers_factory()
    from .backend import TransformersBackend
    return TransformersBackend(args.model, constrain_json=args.constrain_json,
                               kernel_profile=str(kernel_profile.resolve()) if kernel_profile else None,
                               precision=getattr(args, "precision", "nf4"), kernel_warmup=kernel_warmup,
                               prefix_cache=getattr(args, "prefix_cache", False))


def select_backend(args, *, transformers_factory=None, announce=print, choice: BackendChoice | None = None):
    """Return the backend object for `args.model`, announcing and recording which one was chosen.

    Pass `choice` (from `preflight_backend`) to reuse an earlier decision without announcing it twice.
    """
    if choice is None:
        choice = choose_backend(args, check_runtime=transformers_factory is None, announce=announce)
    return build_backend(args, choice, transformers_factory=transformers_factory)
