"""Persistent ASR/LLM workers. Workers never receive dataset records or ToolEnv."""
from __future__ import annotations

import argparse
import random
import time

from .process_rpc import PipeChannel, encode, receive


def serve(sock, handler, provenance):
    sock.sendall(encode({"id": 0, "ok": True, "data": provenance}))
    buffer = bytearray()
    while True:
        try:
            request = receive(sock, buffer)
        except EOFError:
            return
        try:
            result = handler(request["data"])
            response = {"id": request["id"], "ok": True, "data": result}
        except Exception as exc:
            response = {"id": request["id"], "ok": False,
                        "error": {"type": type(exc).__name__, "message": str(exc)}}
        sock.settimeout(None)
        sock.sendall(encode(response))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-fd", type=int, required=True)
    parser.add_argument("--write-fd", type=int, required=True)
    parser.add_argument("--role", choices=("asr", "llm"), required=True)
    parser.add_argument("--model", choices=("qwen3", "qwen3.5"), default="qwen3.5")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--kernel-profile")
    args = parser.parse_args(argv)
    sock = PipeChannel(args.read_fd, args.write_fd)
    try:
        random.seed(0)
        import numpy as np
        np.random.seed(0)
        if args.role == "llm":
            from .backend import TransformersBackend
            backend = TransformersBackend(args.model, constrain_json=True, audit=args.audit,
                                          kernel_profile=args.kernel_profile)
            backend.generate([{"role": "user", "content": 'Reply only with {"action":"finish"}.'}],
                             max_new_tokens=64, deadline=time.monotonic() + 120)
            backend.generations.clear()
            def handler(data):
                if set(data) != {"op", "messages", "max_new_tokens", "deadline"} or data["op"] != "generate":
                    raise ValueError("invalid LLM request")
                offset = len(backend.generations)
                backend.torch.cuda.reset_peak_memory_stats()
                output = backend.generate(data["messages"], max_new_tokens=data["max_new_tokens"], deadline=data["deadline"])
                return {"output": output, "generations": backend.generations[offset:],
                        "peak_allocated_gib": backend.torch.cuda.max_memory_allocated() / 2**30}
            provenance = {"role": "llm", **backend.provenance}
        else:
            from .asr_worker import ASR_MODEL, ASR_REVISION, create_recognizer
            from .sample_runtime import recognize_job
            recognizer = create_recognizer(args.device)
            revision = getattr(recognizer._pipe.model.config, "_commit_hash", None)
            if revision != ASR_REVISION or args.batch_size <= 0:
                raise ValueError("ASR revision or batch size differs")
            import torch
            cuda = args.device.startswith("cuda")
            def handler(data):
                if set(data) != {"op", "job", "data_root", "split"} or data["op"] != "recognize":
                    raise ValueError("invalid ASR request")
                return recognize_job(data["job"], recognizer=recognizer, data_root=data["data_root"],
                    split=data["split"], batch_size=args.batch_size,
                    synchronize=torch.cuda.synchronize if cuda else lambda: None)
            provenance = {"role": "asr", "model_id": ASR_MODEL, "revision": revision,
                "settings": recognizer.settings(), "cache_reuse": False, "batch_size": args.batch_size,
                "batch_policy": "min(sample_clips, configured_batch_size)"}
        serve(sock, handler, provenance)
    except Exception as exc:
        try:
            sock.sendall(encode({"id": 0, "ok": False,
                "error": {"type": type(exc).__name__, "message": str(exc)}}))
        finally:
            raise
    finally:
        sock.close()


if __name__ == "__main__":
    main()
