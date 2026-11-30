"""Release agent settings: one config file read by every submission entry point."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from codes.agent.release_config import load_agent_settings
from tests import test_docker_predict as docker_tests

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "configs/release_agent_v1.json"
ORGANIZER_FILES = (ROOT / "configs/agent_demonstration_bank_v1.json").exists() and (ROOT / "configs/agent_demonstrations_v1.json").exists()
skip_without_data = unittest.skipUnless(ORGANIZER_FILES, "needs the demonstration files built from the organizer data (docs/REPRODUCE.md)")


class LoadTests(unittest.TestCase):
    def write(self, document):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "config.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    @skip_without_data
    def test_repository_release_config_loads_with_all_files(self):
        settings = load_agent_settings(RELEASE, ROOT)
        self.assertEqual(settings.guard_mode, "enforce")
        self.assertIsNotNone(settings.argument_policy)
        self.assertIsNotNone(settings.clarification_policy)
        self.assertTrue(settings.demonstrations.is_file())
        self.assertEqual(set(settings.run_options()), {"argument_policy", "clarification_policy", "number_hints",
                                                       "date_hints", "contact_canonical", "contact_recovery",
                                                   "ask_when_ambiguous"})
        for key in ("config_sha256", "demonstrations_sha256", "argument_policy_sha256", "clarification_policy_sha256"):
            self.assertEqual(len(settings.provenance[key]), 64)

    def test_defaults_are_off(self):
        settings = load_agent_settings(self.write({"schema": "lifemate-agent-release-v1"}), ROOT)
        self.assertEqual(settings.run_options(), {"argument_policy": None, "clarification_policy": None,
                                                  "number_hints": False, "date_hints": False, "contact_canonical": False,
                                                  "contact_recovery": False, "ask_when_ambiguous": False})

    @skip_without_data
    def test_exclusion_check_reaches_run_options_only_when_on(self):
        for mode in ("audit", "block"):
            settings = load_agent_settings(self.write({"schema": "lifemate-agent-release-v1", "exclusion_check": mode}), ROOT)
            self.assertEqual(settings.run_options()["exclusion_check"], mode)
        off = load_agent_settings(self.write({"schema": "lifemate-agent-release-v1", "exclusion_check": "off"}), ROOT)
        self.assertNotIn("exclusion_check", off.run_options())
        self.assertNotIn("exclusion_check", load_agent_settings(RELEASE, ROOT).run_options())

    def test_rejects_bad_documents(self):
        for document in ({"schema": "other"}, {"schema": "lifemate-agent-release-v1", "typo_flag": True},
                         {"schema": "lifemate-agent-release-v1", "number_hints": "yes"},
                         {"schema": "lifemate-agent-release-v1", "guard_mode": "loud"},
                         {"schema": "lifemate-agent-release-v1", "exclusion_check": "maybe"}):
            with self.assertRaises(ValueError, msg=document):
                load_agent_settings(self.write(document), ROOT)
        with self.assertRaises(FileNotFoundError):
            load_agent_settings(self.write({"schema": "lifemate-agent-release-v1",
                                            "argument_policy": "configs/missing.json"}), ROOT)


class DockerLoopTests(unittest.TestCase):
    # Reuse the docker loop fixture without re-running its tests here.
    fixture = docker_tests.PredictTests
    setUp, backend, run_predict = fixture.setUp, fixture.backend, fixture.run_predict

    @skip_without_data
    def test_settings_reach_every_sample(self):
        settings = load_agent_settings(RELEASE, ROOT)
        seen = []

        def spy(sample_id, request, **kwargs):
            seen.append(kwargs)
            raise RuntimeError("stop")
        with patch("codes.agent.docker_predict.run_sample", side_effect=spy):
            self.run_predict(settings=settings)
        self.assertEqual(len(seen), 3)
        for kwargs in seen:
            self.assertIs(kwargs["argument_policy"], settings.argument_policy)
            self.assertIs(kwargs["clarification_policy"], settings.clarification_policy)
            self.assertEqual(kwargs["guard_mode"], "enforce")
            self.assertIsNotNone(kwargs["demonstrations"])
            for flag in ("number_hints", "date_hints", "contact_canonical", "contact_recovery"):
                self.assertEqual(kwargs[flag], getattr(settings, flag))


if __name__ == "__main__":
    unittest.main()
