import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from codes.agent.predict import validate_timed_rows
from codes.agent.runner import Limits
from codes.agent.sample_runtime import SampleBudget, audio_job, audio_path, run_audio_sample
from tests.test_agent_runner import Backend, Clock, Env, FINISH, call


CATALOG = {"apps": [{"tools": [{"name": "wallet.pay", "parameters": {}},
                                  {"name": "sys.ask_missing_info", "parameters": {}}]}]}


class SampleRuntimeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)
        p = self.data / "private_test/audio/a.wav"
        p.parent.mkdir(parents=True)
        p.write_bytes(b"fixture audio")
        self.record = {"id": "fixture", "audio": "audio/a.wav", "audio_text": "SECRET_REFERENCE",
            "label": {"secret": "SECRET_LABEL"}, "context": {"installed_apps": {"wallet": {"tools": ["wallet.pay"]}}},
            "history": [{"role": "user", "audio": "audio/a.wav", "audio_text": "SECRET_REFERENCE"},
                        {"role": "assistant", "text": "Earlier", "tool_calls": []}]}
        self.clock, self.env, self.created, self.asr_calls = Clock(), Env(), [], []
        def asr(data, *, deadline):
            self.asr_calls.append(data)
            self.clock.now += 3
            job = data["job"]
            return {"id": job["id"], "clips": [{**c, "text": "recognized"} for c in job["clips"]],
                    "asr_seconds": 3, "peak_allocated_gib": None}
        self.asr = SimpleNamespace(request=asr)

    def run_audio(self, backend=None, **kwargs):
        if backend is None:
            backend = Backend([FINISH])
            backend.is_production = True
        self.backend = backend
        def env_factory():
            self.created.append(True)
            return self.env
        return run_audio_sample(self.record, catalog=CATALOG, data_root=self.data, split="private_test",
            env_factory=env_factory, asr_client=self.asr, backend=backend, clock=self.clock,
            guard_mode="off", **kwargs)

    def test_one_clock_original_indices_and_no_reference_handoff(self):
        sample = self.run_audio()
        self.assertEqual(self.created, [True])
        self.assertEqual(sample.time_ms, 3000)
        self.assertEqual(sample.row["time"], 3000)
        self.assertEqual([c["turn_index"] for c in self.asr_calls[0]["job"]["clips"]], [None, 0])
        self.assertNotIn("SECRET", str(self.asr_calls))
        self.assertNotIn("SECRET", str(self.backend.messages))
        validate_timed_rows([sample.row], ["fixture"])

    def test_completed_write_survives_later_model_timeout(self):
        def hook(messages, tokens, deadline):
            self.assertEqual(deadline, 28)
            if len(backend.messages) == 2:
                self.clock.now = deadline
                raise TimeoutError("stalled model")
        backend = Backend([call(amount=10), FINISH], hook=hook)
        backend.is_production = True
        sample = self.run_audio(backend)
        self.assertEqual(sample.result.termination_reason, "deadline")
        self.assertEqual(sample.time_ms, 28000)
        self.assertEqual(sample.row["tool_calls"], [{"name": "wallet.pay", "arguments": {"amount": 10}}])
        self.assertEqual(self.env.balance, 90)
        self.assertEqual(self.created, [True])

    def test_shared_budget_deducts_asr_from_agent_time(self):
        deadlines = []
        def hook(messages, tokens, deadline):
            deadlines.append(deadline)
            if self.clock.now + 28 >= deadline:
                self.clock.now = deadline
                raise TimeoutError("bounded wait")
        backend = Backend([FINISH], hook=hook)
        backend.is_production = True
        sample = self.run_audio(backend, budget=SampleBudget(30, 2, 8))
        self.assertEqual(deadlines, [28])
        self.assertEqual(sample.time_ms, 28000)
        self.assertEqual(sample.row["tool_calls"], [])

    def test_legacy_control_keeps_independent_agent_cap(self):
        deadlines = []
        def hook(messages, tokens, deadline):
            deadlines.append(deadline)
            self.clock.now = 30.5
        backend = Backend([FINISH], hook=hook)
        backend.is_production = True
        sample = self.run_audio(backend, mode="legacy")
        self.assertEqual(deadlines, [31])
        self.assertEqual(sample.time_ms, 30500)
        self.assertFalse(sample.timing["within_budget"])

    def test_asr_timeout_exports_actual_empty_snapshot_without_agent_or_retry(self):
        calls = []
        def stalled(data, *, deadline):
            calls.append(data)
            self.clock.now = deadline
            raise TimeoutError("ASR stalled")
        self.asr.request = stalled
        sample = self.run_audio()
        self.assertEqual(sample.result.termination_reason, "asr_deadline")
        self.assertEqual(sample.row["tool_calls"], [])
        self.assertEqual(sample.row["state_hash"], self.env.get_state_hash())
        self.assertEqual(self.created, [True])
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.backend.messages, [])

    def test_missing_snapshot_blocks_export(self):
        self.env = Env(bad_snapshot=True)
        sample = self.run_audio()
        self.assertIsNone(sample.row)

    def test_forged_recognition_does_not_fall_back_to_reference(self):
        original = self.asr.request
        def corrupt(data, *, deadline):
            row = original(data, deadline=deadline)
            row["clips"][0]["text"] = " "
            return row
        self.asr.request = corrupt
        sample = self.run_audio()
        self.assertEqual(sample.result.termination_reason, "request_preparation_error")
        self.assertEqual(sample.row["tool_calls"], [])
        self.assertEqual(self.backend.messages, [])

    def test_paths_cannot_read_environment_or_escape(self):
        for path in ('private_test_environment/state.json', '../x.wav', '/tmp/x.wav', 'audio/../state.wav'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                audio_path(self.data, 'private_test', path)
        outside = self.data / 'outside.wav'
        outside.write_bytes(b'outside')
        (self.data / 'private_test/audio/link.wav').symlink_to(outside)
        with self.assertRaises(ValueError):
            audio_path(self.data, 'private_test', 'audio/link.wav')

    def test_invalid_time_units_and_export_shape_rejected(self):
        row = self.run_audio().row
        for time_value in (-1, True, 1.5, float('inf')):
            with self.subTest(time_value=time_value), self.assertRaises(ValueError):
                validate_timed_rows([{**row, 'time': time_value}], ['fixture'])
        with self.assertRaises(ValueError):
            validate_timed_rows([{**row, 'seconds': .1}], ['fixture'])

    def test_invalid_budgets_rejected(self):
        for kwargs in ({'seconds': 0}, {'reserve_seconds': 30}, {'asr_seconds': float('inf')}, {'seconds': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SampleBudget(**kwargs)


if __name__ == '__main__':
    unittest.main()
