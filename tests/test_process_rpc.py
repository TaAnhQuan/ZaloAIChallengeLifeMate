from pathlib import Path
import sys
import tempfile
import time
import unittest

from codes.agent.inputs import AgentRequest
from codes.agent.process_rpc import ProcessBackend, ProcessClient, decode
from codes.agent.runner import Limits, run_sample
from tests.test_agent_runner import Env


ROOT = Path(__file__).resolve().parents[1]


class ProcessRPCTests(unittest.TestCase):
    def client(self, mode="echo"):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        client = ProcessClient(sys.executable, ["-m", "tests.rpc_fixture", "--mode", mode],
            cwd=ROOT, log_path=Path(temporary.name) / "worker.log", startup_seconds=10)
        self.addCleanup(client.close)
        return client

    def test_late_response_discarded_before_next_request(self):
        client = self.client()
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            client.request({"value": "late", "delay": .3}, deadline=started + .05)
        self.assertLess(time.monotonic() - started, .2)
        self.assertEqual(client.pending, 1)
        result = client.request({"value": "fresh"}, deadline=time.monotonic() + 2)
        self.assertEqual(result, {"value": "fresh"})
        self.assertEqual([r["id"] for r in client.discarded], [1])

    def test_waiting_for_old_work_does_not_queue_or_retry_requests(self):
        client = self.client()
        with self.assertRaises(TimeoutError):
            client.request({"delay": .25}, deadline=time.monotonic() + .02)
        with self.assertRaises(TimeoutError):
            client.request({"must_not_be_sent": True}, deadline=time.monotonic() + .02)
        self.assertEqual(client.sequence, 1)
        self.assertEqual(client.pending, 1)
        self.assertEqual(client.request({"next": True}, deadline=time.monotonic() + 2), {"next": True})
        self.assertEqual(client.sequence, 2)

    def test_partial_frame_survives_timeout_without_crossing_samples(self):
        client = self.client("partial")
        with self.assertRaises(TimeoutError):
            client.request({"old": True}, deadline=time.monotonic() + .04)
        self.assertEqual(len(client.buffer), 2)
        self.assertEqual(client.request({"new": True}, deadline=time.monotonic() + 2), {"new": True})
        self.assertEqual(len(client.discarded), 1)

    def test_malformed_frames_close_connection(self):
        client = self.client("oversized")
        with self.assertRaisesRegex(ValueError, "frame length"):
            client.request({}, deadline=time.monotonic() + 2)
        self.assertTrue(client.dead)
        with self.assertRaises(RuntimeError):
            client.request({}, deadline=time.monotonic() + 2)

    def test_error_response_not_retried_and_future_request_is_distinct(self):
        client = self.client()
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            client.request({"error": True}, deadline=time.monotonic() + 2)
        self.assertEqual(client.request({"after": True}, deadline=time.monotonic() + 2), {"after": True})
        self.assertEqual(client.sequence, 2)

    def test_parent_retains_executed_write_when_worker_stalls(self):
        client = self.client("actions")
        backend = ProcessBackend(client)
        env, constructions = Env(), []
        request = AgentRequest("Pay", {}, (), ({"name": "wallet.pay"},))
        def factory():
            constructions.append(True)
            return env
        started = time.monotonic()
        result = run_sample("fixture", request, env_factory=factory, backend=backend,
                            limits=Limits(seconds=.15), guard_mode="off", release=False)
        self.assertLess(time.monotonic() - started, .3)
        self.assertEqual(result.termination_reason, "deadline")
        self.assertEqual(constructions, [True])
        self.assertEqual(result.submission["tool_calls"], [{"name": "wallet.pay", "arguments": {"amount": 10}}])
        self.assertEqual(env.balance, 90)
        self.assertEqual(backend.generate([], max_new_tokens=20, deadline=time.monotonic() + 2), '{"action":"finish"}')
        self.assertEqual(env.balance, 90)  # The late amount=999 action never executes.
        self.assertEqual(len(client.discarded), 1)

    def test_strict_json_and_finite_deadlines(self):
        for content in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'):
            with self.subTest(content=content), self.assertRaises(ValueError):
                decode(content)
        client = self.client()
        with self.assertRaises(ValueError):
            client.request({}, deadline=float("inf"))


if __name__ == "__main__":
    unittest.main()
