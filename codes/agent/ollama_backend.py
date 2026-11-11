"""Ollama chat backend for development benchmarks (standard library only).

Not a release backend: it is not revision-pinned, runs outside this process, and may use a model above the
competition's 5B limit. `is_production` is therefore False, so `run_sample(release=True)` and complete submission
export refuse it. Use it to exercise the pipeline and score a locally available model.
"""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request

from .constraints import ACTION_SCHEMA


DEFAULT_URL = "http://127.0.0.1:11434"
LLM_LIMIT_BILLIONS = 5.0
BYTES_PER_TOKEN = 3          # conservative estimate: Ollama has no tokenizer endpoint


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))      # never route localhost via a proxy


def normalize_url(url: str | None) -> str:
    url = (url or DEFAULT_URL).strip()
    if url.startswith("0.0.0.0"):
        url = "127.0.0.1" + url[len("0.0.0.0"):]
    return (url if "://" in url else f"http://{url}").rstrip("/")


def _get_json(url: str, timeout: float):
    with _opener().open(url, timeout=timeout) as response:
        return json.load(response)


def list_models(url: str, timeout: float = 3.0) -> dict[str, dict] | None:
    """name -> tag entry from /api/tags, or None when the server is unreachable."""
    try:
        models = _get_json(f"{url}/api/tags", timeout).get("models", [])
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return {m["name"]: m for m in models if isinstance(m, dict) and "name" in m}


def server_version(url: str):
    try:
        return _get_json(f"{url}/api/version", 3.0).get("version")
    except (urllib.error.URLError, OSError, ValueError):
        return None


def parameter_billions(text) -> float | None:
    """'9.7B' -> 9.7, '800M' -> 0.8, anything else -> None."""
    if not isinstance(text, str) or len(text) < 2:
        return None
    unit = {"B": 1.0, "M": 0.001}.get(text[-1].upper())
    try:
        return float(text[:-1]) * unit if unit else None
    except ValueError:
        return None


class _ApproxTokenizer:
    """Prompt-size estimate for the benchmark's pre-flight context check (exact counts come from each reply)."""

    @staticmethod
    def render(messages) -> str:
        return "\n".join(f"<{m['role']}>{m['content']}" for m in messages)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return self.render(messages)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [0] * -(-len(text.encode("utf-8")) // BYTES_PER_TOKEN)}


class _NoGpuMemory:
    """Ollama owns the GPU; this process cannot measure it."""

    class cuda:
        @staticmethod
        def reset_peak_memory_stats():
            return None

        @staticmethod
        def max_memory_allocated():
            return 0


class OllamaBackend:
    is_production = False

    def __init__(self, tag: str, *, url: str | None = None, info: dict | None = None,
                 context_limit: int = 16384, constrain_json: bool = False):
        if not 256 < context_limit <= 16384:
            raise ValueError("context limit must be between 257 and 16384")
        self.url = normalize_url(url)
        if info is None:
            models = list_models(self.url)
            if models is None or tag not in models:
                raise RuntimeError(f"Ollama model {tag!r} is not available at {self.url}")
            info = models[tag]
        self.tag, self.info = tag, info
        self.context_limit = context_limit
        self.constrain_json = constrain_json
        self.tokenizer, self.torch = _ApproxTokenizer(), _NoGpuMemory()
        self.generations = []
        details = info.get("details", {})
        size = details.get("parameter_size")
        billions = parameter_billions(size)
        self.load_seconds = 0.0
        self.provenance = {
            "backend": "ollama", "model_id": tag, "revision": info.get("digest"), "ollama_url": self.url,
            "ollama_version": server_version(self.url), "parameter_size": size,
            "quantization": details.get("quantization_level"), "family": details.get("family"),
            "within_llm_size_limit": None if billions is None else billions < LLM_LIMIT_BILLIONS,
            "temperature": 0, "top_k": 1, "seed": 0, "do_sample": False, "enable_thinking": False,
            "context_limit": context_limit, "constrain_json": constrain_json,
            "constraint": "Ollama structured output (JSON schema)" if constrain_json else None,
            "token_counts": "per reply from Ollama (prompt_eval_count excludes reused prompt-cache tokens); "
                            f"pre-flight context check estimates utf-8 bytes / {BYTES_PER_TOKEN}",
            "gpu_memory": "not measured (peak_allocated_gib is 0)",
            "production_backend": False, "load_seconds": self.load_seconds}

    def generate(self, messages, *, max_new_tokens: int, deadline: float) -> str:
        if time.monotonic() >= deadline:
            raise TimeoutError("generation deadline exhausted")
        estimate = len(self.tokenizer(self.tokenizer.render(messages))["input_ids"])
        if estimate + max_new_tokens > self.context_limit:
            raise ValueError(f"context overflow (estimated): {estimate}+{max_new_tokens}>{self.context_limit}")
        started = time.monotonic()
        body = {"model": self.tag, "messages": messages, "stream": True, "think": False, "keep_alive": "30m",
                "options": {"temperature": 0, "top_k": 1, "seed": 0, "num_predict": max_new_tokens,
                            "num_ctx": self.context_limit}}
        if self.constrain_json:
            body["format"] = ACTION_SCHEMA
        request = urllib.request.Request(
            f"{self.url}/api/chat", data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        parts, final, interrupted = [], {}, False
        try:
            with _opener().open(request, timeout=max(deadline - time.monotonic(), 0.5)) as response:
                for raw in response:
                    if not raw.strip():
                        continue
                    chunk = json.loads(raw)
                    if chunk.get("error"):
                        raise RuntimeError(f"Ollama error: {chunk['error']}")
                    parts.append(chunk.get("message", {}).get("content", ""))
                    if chunk.get("done"):
                        final = chunk
                        break
                    if time.monotonic() >= deadline:
                        interrupted = True                 # leaving the block closes the stream and stops Ollama
                        break
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Ollama HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from exc
        except urllib.error.URLError as exc:
            if not isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise RuntimeError(f"Ollama unreachable at {self.url}: {exc.reason}") from exc
            interrupted = True
        except (socket.timeout, TimeoutError):
            interrupted = True
        output = "".join(parts)
        record = {"input_tokens": final.get("prompt_eval_count", estimate),
                  "output_tokens": final.get("eval_count", 0), "seconds": time.monotonic() - started,
                  "deadline_reached": interrupted or time.monotonic() >= deadline}
        self.generations.append(record)
        if not interrupted and final.get("done_reason") == "length":
            record["truncated_output"] = output
            raise RuntimeError("generation token limit reached; action not executed")
        return output
