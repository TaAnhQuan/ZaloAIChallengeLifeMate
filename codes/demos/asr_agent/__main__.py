"""python -m codes.demos.asr_agent "Transcribe the final request of public_0002" [--interactive] [--bench 16]

Run from the repository root with the project venv (needs `pip install langchain langchain-ollama`, a running
Ollama with qwen3.5:9b, and the ASR stack). `--bench N` skips the LLM and times the three ASR modes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def print_message(message) -> None:
    kind = message.type
    if kind == "ai" and getattr(message, "tool_calls", None):
        for call in message.tool_calls:
            print(f"[tool call] {call['name']}({json.dumps(call['args'], ensure_ascii=False)})", flush=True)
    elif kind == "tool":
        print(f"[tool result] {str(message.content)[:1500]}", flush=True)
    elif kind == "ai" and message.content:
        print(f"\n{message.content}\n", flush=True)


def check_ollama(url: str, model: str) -> None:
    """Fail early with a readable message if Ollama is unreachable or lacks the model."""
    import urllib.error
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # never go through a proxy
    try:
        with opener.open(f"{url.rstrip('/')}/api/tags", timeout=5) as response:
            names = [m["name"] for m in json.load(response).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise SystemExit(f"Cannot reach Ollama at {url} ({e}).\n"
                         "Start it (open the Ollama app, or run `ollama serve`) and check `ollama list`. "
                         "If Ollama listens elsewhere, pass --ollama-url or set OLLAMA_HOST.")
    if model not in names and f"{model}:latest" not in names:
        raise SystemExit(f"Ollama at {url} has no model {model!r}. Available: {', '.join(names) or 'none'}. "
                         f"Run `ollama pull {model}`.")


def default_model(url: str, fallback: str = "qwen3.5:9b") -> str:
    """First installed tag of backend_select.PREFERRED_LOCAL_TAGS (comment that list out to disable), else fallback."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from codes.agent.backend_select import PREFERRED_LOCAL_TAGS
    from codes.agent.ollama_backend import list_models
    installed = list_models(url) or {}
    return next((tag for tag in PREFERRED_LOCAL_TAGS if tag in installed), fallback)


def ollama_url(args) -> str:
    host = args.ollama_url or os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
    host = host.strip()
    if host.startswith("0.0.0.0"):
        host = "127.0.0.1" + host[len("0.0.0.0"):]
    return host if "://" in host else f"http://{host}"


def make_asr(args):
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".runtime" / "huggingface"))
    sys.path.insert(0, str(PROJECT_ROOT))
    from codes.zaic_asr import ASR, configure_determinism

    configure_determinism(0)          # safe here: the LLM runs in the separate Ollama process
    asr = ASR(device=args.device, offline=args.offline, memory_cache=args.cache)
    print(f"Loading ASR ({asr.model_id}, revision {asr.revision}) ...", flush=True)
    return asr.warmup()


def bench(asr, args) -> int:
    """No LLM: the same clips through each mode, with timing and agreement."""
    from codes.demos.asr_agent.tools import MODES, transcribe_paths

    root = Path(args.data_root)
    with open(root / "public_test" / "public_test.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()][:args.bench]
    paths = [root / "public_test" / r["audio"] for r in records]
    runs = {}
    for mode in MODES:
        asr.clear_cache()
        runs[mode] = transcribe_paths(asr, paths, mode=mode, workers=args.workers)
        print(f"{mode:8s} workers={runs[mode]['workers']} {runs[mode]['seconds']:7.2f}s "
              f"{runs[mode]['seconds'] / max(len(paths), 1):.3f}s/clip", flush=True)
    base = [r["text"] for r in runs["batch"]["results"]]
    for mode in MODES:
        same = sum(a == b["text"] for a, b in zip(base, runs[mode]["results"]))
        print(f"{mode:8s} identical to batch: {same}/{len(paths)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", help="what to ask the agent")
    ap.add_argument("--interactive", action="store_true", help="chat until an empty line")
    ap.add_argument("--bench", type=int, metavar="N", help="time single/batch/threads on N public-test clips (no LLM)")
    ap.add_argument("--model", default=None,
                    help="Ollama tag (default: the first PREFERRED_LOCAL_TAGS entry installed, else qwen3.5:9b)")
    ap.add_argument("--ollama-url", default=None, help="default http://localhost:11434")
    ap.add_argument("--think", action="store_true", help="let the model use its reasoning mode (slower)")
    ap.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--device", default=None, help="cuda:0, cpu, ... (default: cuda if available)")
    ap.add_argument("--workers", type=int, default=4, help="threads for mode 'threads'")
    ap.add_argument("--cache", action="store_true", help="remember transcripts in memory (off by default for timing)")
    ap.add_argument("--no-offline", dest="offline", action="store_false", help="allow model downloads")
    args = ap.parse_args(argv)
    if not (args.question or args.interactive or args.bench):
        ap.error("give a question, --interactive, or --bench N")

    if not args.bench:                                      # check the LLM first, before the slow ASR load
        url = ollama_url(args)
        os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY"), "localhost,127.0.0.1,::1"]))
        os.environ["no_proxy"] = os.environ["NO_PROXY"]
        args.model = args.model or default_model(url)
        print(f"LLM: {args.model}", flush=True)
        check_ollama(url, args.model)
    asr = make_asr(args)
    if args.bench:
        return bench(asr, args)

    from codes.demos.asr_agent.agent import build_agent, run
    from codes.demos.asr_agent.tools import build_tools

    agent = build_agent(build_tools(asr, Path(args.data_root), args.workers), model=args.model,
                        base_url=url, reasoning=args.think)
    if args.question:
        run(agent, args.question, print_message)
    while args.interactive:
        try:
            question = input("you> ").strip()
        except EOFError:
            break
        if not question:
            break
        run(agent, question, print_message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
