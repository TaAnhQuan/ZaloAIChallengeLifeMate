import argparse
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from codes.agent import backend_select
from codes.agent.backend import MODELS
from codes.agent.backend_select import (OLLAMA_CANDIDATES, add_backend_arguments, find_ollama_model,
                                         preflight_backend, runtime_snapshot_status, select_backend)
from codes.agent.constraints import ACTION_SCHEMA
from codes.agent.ollama_backend import OllamaBackend, normalize_url, parameter_billions
from codes.agent.runner import Limits, run_sample
from codes.evaluation.benchmark_report import predictions_from_traces


def tag_entry(name, size, digest="sha256:abc"):
    return {"name": name, "model": name, "digest": digest,
            "details": {"parameter_size": size, "quantization_level": "Q4_K_M", "family": "qwen35"}}


class FakeOllama:
    """Local HTTP server that speaks the few Ollama endpoints the backend uses."""

    def __init__(self, models, replies=None, delay=0.0, done_reason="stop"):
        self.models, self.requests = models, []
        self.replies = replies or ['{"action":"finish"}']
        self.delay, self.done_reason = delay, done_reason
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, payload, lines=False):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson" if lines else "application/json")
                self.end_headers()
                if lines:
                    for item in payload:
                        self.wfile.write((json.dumps(item) + "\n").encode())
                        self.wfile.flush()
                        if outer.delay and not item.get("done"):
                            time.sleep(outer.delay)
                else:
                    self.wfile.write(json.dumps(payload).encode())

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send({"models": list(outer.models.values())})
                elif self.path == "/api/version":
                    self._send({"version": "0.0-test"})
                else:
                    self.send_error(404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                text = outer.replies[min(len(outer.requests), len(outer.replies)) - 1]
                chunks = [{"message": {"role": "assistant", "content": part}, "done": False}
                          for part in (text[:5], text[5:])]
                chunks.append({"message": {"role": "assistant", "content": ""}, "done": True,
                               "done_reason": outer.done_reason, "prompt_eval_count": 42, "eval_count": 7})
                self._send(chunks, lines=True)

        class QuietServer(ThreadingHTTPServer):
            def handle_error(self, request, client_address):
                pass                      # the client closing the stream early is expected

        self.server = QuietServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def args(**kwargs):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5")
    parser.add_argument("--constrain-json", action="store_true")
    add_backend_arguments(parser)
    parsed = parser.parse_args([])
    for key, value in kwargs.items():
        setattr(parsed, key, value)
    return parsed


class HelperTests(unittest.TestCase):
    def test_parameter_size_parsing(self):
        self.assertAlmostEqual(parameter_billions("9.7B"), 9.7)
        self.assertAlmostEqual(parameter_billions("800M"), 0.8)
        self.assertIsNone(parameter_billions("big"))
        self.assertIsNone(parameter_billions(None))

    def test_url_normalization(self):
        self.assertEqual(normalize_url(None), "http://127.0.0.1:11434")
        self.assertEqual(normalize_url("0.0.0.0:11434"), "http://127.0.0.1:11434")
        self.assertEqual(normalize_url("http://host:1/"), "http://host:1")

    def test_preferred_local_tag_wins_and_can_be_switched_off(self):
        models = {"qwen3.5:4b": tag_entry("qwen3.5:4b", "4.7B"), "gemma4:e4b": tag_entry("gemma4:e4b", "8.0B")}
        self.assertEqual(find_ollama_model("qwen3.5", models)[0], "gemma4:e4b")
        self.assertEqual(find_ollama_model("qwen3", models)[0], "gemma4:e4b")
        self.assertEqual(find_ollama_model("qwen3.5", models, "qwen3.5:4b")[0], "qwen3.5:4b")   # explicit tag still wins
        with patch.object(backend_select, "PREFERRED_LOCAL_TAGS", ()):
            self.assertEqual(find_ollama_model("qwen3.5", models)[0], "qwen3.5:4b")

    def test_candidate_lookup_prefers_the_smaller_model_and_honours_an_explicit_tag(self):
        models = {"qwen3.5:9b": tag_entry("qwen3.5:9b", "9.7B"), "qwen3.5:4b": tag_entry("qwen3.5:4b", "4.7B")}
        self.assertEqual(find_ollama_model("qwen3.5", models)[0], "qwen3.5:4b")
        self.assertEqual(find_ollama_model("qwen3.5", models, "qwen3.5:9b")[0], "qwen3.5:9b")
        self.assertIsNone(find_ollama_model("qwen3.5", {"llama3:8b": tag_entry("llama3:8b", "8B")}))
        self.assertIn("qwen3.5:9b", OLLAMA_CANDIDATES["qwen3.5"])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.notes = []
        self.runtime_calls = []

    def runtime(self):
        self.runtime_calls.append(1)
        return "runtime-backend"

    def select(self, **kwargs):
        return select_backend(args(**kwargs), transformers_factory=self.runtime, announce=self.notes.append)

    def test_auto_uses_a_local_ollama_model_when_it_exists(self):
        server = FakeOllama({"qwen3.5:9b": tag_entry("qwen3.5:9b", "9.7B")})
        self.addCleanup(server.close)
        backend = self.select(ollama_url=server.url)
        self.assertIsInstance(backend, OllamaBackend)
        self.assertEqual(backend.tag, "qwen3.5:9b")
        self.assertEqual(self.runtime_calls, [])
        self.assertFalse(backend.is_production)
        self.assertFalse(backend.provenance["within_llm_size_limit"])
        self.assertTrue(any("DEVELOPMENT ONLY" in n for n in self.notes))
        self.assertTrue(any("WARNING" in n and "5B" in n for n in self.notes))

    def test_auto_falls_back_to_the_runtime_model_when_the_tag_is_missing(self):
        server = FakeOllama({"llama3:8b": tag_entry("llama3:8b", "8B")})
        self.addCleanup(server.close)
        self.assertEqual(self.select(ollama_url=server.url), "runtime-backend")
        self.assertEqual(self.runtime_calls, [1])

    def test_auto_falls_back_when_ollama_is_not_running(self):
        self.assertEqual(self.select(ollama_url="http://127.0.0.1:9"), "runtime-backend")

    def test_transformers_choice_ignores_ollama(self):
        server = FakeOllama({"qwen3.5:9b": tag_entry("qwen3.5:9b", "9.7B")})
        self.addCleanup(server.close)
        self.assertEqual(self.select(backend="transformers", ollama_url=server.url), "runtime-backend")

    def test_forced_ollama_or_explicit_tag_fails_instead_of_falling_back(self):
        with self.assertRaises(SystemExit):
            self.select(backend="ollama", ollama_url="http://127.0.0.1:9")
        server = FakeOllama({"qwen3.5:9b": tag_entry("qwen3.5:9b", "9.7B")})
        self.addCleanup(server.close)
        with self.assertRaises(SystemExit):
            self.select(ollama_url=server.url, ollama_model="qwen3.5:70b")
        self.assertEqual(self.runtime_calls, [])


class RuntimeSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {"HF_HOME": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        repo, revision = MODELS["qwen3.5"]
        self.snapshot = Path(self.tmp.name) / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision

    def write(self, *names):
        self.snapshot.mkdir(parents=True, exist_ok=True)
        for name in names:
            (self.snapshot / name).write_text("{}", encoding="utf-8")

    def test_missing_snapshot_is_reported(self):
        complete, missing = runtime_snapshot_status("qwen3.5")
        self.assertFalse(complete)
        self.assertIn("nothing downloaded", missing[0])

    def test_metadata_without_weight_shards_is_incomplete_and_names_the_shards(self):
        self.write("config.json", "tokenizer_config.json", "tokenizer.json")
        (self.snapshot / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}), encoding="utf-8")
        complete, missing = runtime_snapshot_status("qwen3.5")
        self.assertFalse(complete)
        self.assertEqual(missing, ["model-1.safetensors", "model-2.safetensors"])

    def test_complete_sharded_and_single_file_snapshots_pass(self):
        self.write("config.json", "tokenizer_config.json", "tokenizer.json", "model-1.safetensors")
        (self.snapshot / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-1.safetensors"}}), encoding="utf-8")
        self.assertEqual(runtime_snapshot_status("qwen3.5"), (True, []))
        (self.snapshot / "model.safetensors.index.json").unlink()
        self.assertEqual(runtime_snapshot_status("qwen3.5"), (False, ["model.safetensors"]))
        self.write("model.safetensors")
        self.assertEqual(runtime_snapshot_status("qwen3.5"), (True, []))

    def test_incomplete_runtime_stops_selection_with_a_download_hint_and_builds_nothing(self):
        built = []
        with patch.object(backend_select, "build_backend", side_effect=lambda *a, **k: built.append(1)):
            with self.assertRaises(SystemExit) as stop:
                preflight_backend(args(backend="transformers"), announce=lambda *_: None)
            self.assertIn("incomplete", str(stop.exception))
            self.assertIn("snapshot_download", str(stop.exception))
            self.assertIn("Qwen/Qwen3.5-4B", str(stop.exception))
        self.assertEqual(built, [])

    def test_auto_prefers_a_local_ollama_model_even_when_the_runtime_snapshot_is_incomplete(self):
        server = FakeOllama({"qwen3.5:4b": tag_entry("qwen3.5:4b", "4.7B")})
        self.addCleanup(server.close)
        choice = preflight_backend(args(ollama_url=server.url), announce=lambda *_: None)
        self.assertEqual((choice.kind, choice.tag), ("ollama", "qwen3.5:4b"))

    def test_auto_with_nothing_local_and_no_runtime_weights_explains_both(self):
        with self.assertRaisesRegex(SystemExit, "incomplete"):
            preflight_backend(args(ollama_url="http://127.0.0.1:9"), announce=lambda *_: None)


class GenerateTests(unittest.TestCase):
    def backend(self, server, **kwargs):
        return OllamaBackend("qwen3.5:9b", url=server.url, info=tag_entry("qwen3.5:9b", "9.7B"), **kwargs)

    def messages(self):
        return [{"role": "system", "content": "s"}, {"role": "user", "content": "xin chào"}]

    def test_request_is_greedy_no_thinking_and_text_is_joined(self):
        server = FakeOllama({})
        self.addCleanup(server.close)
        backend = self.backend(server)
        out = backend.generate(self.messages(), max_new_tokens=64, deadline=time.monotonic() + 30)
        self.assertEqual(out, '{"action":"finish"}')
        body = server.requests[0]
        self.assertEqual(body["model"], "qwen3.5:9b")
        self.assertIs(body["think"], False)
        self.assertEqual({k: body["options"][k] for k in ("temperature", "top_k", "seed", "num_predict", "num_ctx")},
                         {"temperature": 0, "top_k": 1, "seed": 0, "num_predict": 64, "num_ctx": 16384})
        self.assertNotIn("format", body)
        self.assertEqual(backend.generations[0]["input_tokens"], 42)
        self.assertEqual(backend.generations[0]["output_tokens"], 7)
        self.assertFalse(backend.generations[0]["deadline_reached"])

    def test_constrained_json_sends_the_action_schema(self):
        server = FakeOllama({})
        self.addCleanup(server.close)
        self.backend(server, constrain_json=True).generate(self.messages(), max_new_tokens=64,
                                                           deadline=time.monotonic() + 30)
        self.assertEqual(server.requests[0]["format"], ACTION_SCHEMA)

    def test_token_limit_is_an_error_and_never_returns_output(self):
        server = FakeOllama({}, done_reason="length")
        self.addCleanup(server.close)
        backend = self.backend(server)
        with self.assertRaisesRegex(RuntimeError, "token limit"):
            backend.generate(self.messages(), max_new_tokens=64, deadline=time.monotonic() + 30)
        self.assertIn("truncated_output", backend.generations[0])

    def test_deadline_returns_partial_output_and_marks_it(self):
        server = FakeOllama({}, delay=1.0)
        self.addCleanup(server.close)
        backend = self.backend(server)
        out = backend.generate(self.messages(), max_new_tokens=64, deadline=time.monotonic() + 0.2)
        self.assertEqual(out, '{"act')
        self.assertNotEqual(out, '{"action":"finish"}')
        self.assertTrue(backend.generations[0]["deadline_reached"])

    def test_expired_deadline_and_oversized_prompt_are_rejected_before_any_request(self):
        server = FakeOllama({})
        self.addCleanup(server.close)
        backend = self.backend(server, context_limit=300)
        with self.assertRaises(TimeoutError):
            backend.generate(self.messages(), max_new_tokens=64, deadline=time.monotonic() - 1)
        big = [{"role": "user", "content": "x" * 3000}]
        with self.assertRaisesRegex(ValueError, "context overflow"):
            backend.generate(big, max_new_tokens=64, deadline=time.monotonic() + 30)
        self.assertEqual(server.requests, [])

    def test_unreachable_server_is_a_clear_error(self):
        backend = OllamaBackend("qwen3.5:9b", url="http://127.0.0.1:9", info=tag_entry("qwen3.5:9b", "9.7B"))
        with self.assertRaisesRegex(RuntimeError, "unreachable"):
            backend.generate(self.messages(), max_new_tokens=64, deadline=time.monotonic() + 5)

    def test_shims_satisfy_the_benchmark_loop(self):
        server = FakeOllama({})
        self.addCleanup(server.close)
        backend = self.backend(server)
        prompt = backend.tokenizer.apply_chat_template(self.messages(), tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False)
        self.assertGreater(len(backend.tokenizer(prompt, add_special_tokens=False)["input_ids"]), 0)
        backend.torch.cuda.reset_peak_memory_stats()
        self.assertEqual(backend.torch.cuda.max_memory_allocated(), 0)


class ReleaseGuardTests(unittest.TestCase):
    class Env:
        def get_tool_calls(self):
            return []

        def get_state_hash(self):
            return "0" * 64

    def request(self):
        from codes.agent.inputs import AgentRequest
        return AgentRequest(request_text="hi", context={}, history=(), tools=())

    def test_release_runs_refuse_the_ollama_backend_but_development_runs_work(self):
        server = FakeOllama({})
        self.addCleanup(server.close)
        backend = OllamaBackend("qwen3.5:9b", url=server.url, info=tag_entry("qwen3.5:9b", "9.7B"))
        request = self.request()
        with self.assertRaises(ValueError):
            run_sample("x", request, env_factory=self.Env, backend=backend, limits=Limits(seconds=30))
        result = run_sample("x", request, env_factory=self.Env, backend=backend, limits=Limits(seconds=30),
                            release=backend.is_production)
        self.assertEqual(result.status, "completed")
        self.assertFalse(result.production_backend)

    def test_report_rejects_non_production_traces_unless_explicitly_allowed(self):
        trace = {"submission": {"id": "x", "tool_calls": [], "state_hash": "0" * 64}, "status": "completed",
                 "termination_reason": "finish", "elapsed_seconds": 1.0, "trace": [], "production_backend": False}
        with self.assertRaises(ValueError):
            predictions_from_traces([trace], ["x"])
        self.assertEqual(predictions_from_traces([trace], ["x"], allow_non_production=True)[0]["id"], "x")


if __name__ == "__main__":
    unittest.main()
