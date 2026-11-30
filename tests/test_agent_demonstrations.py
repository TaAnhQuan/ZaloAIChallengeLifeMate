"""Example provenance, evaluation exclusion, and actual-observation isolation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from codes.agent.demonstrations import load_demonstrations, prepare_examples, validate_examples
from codes.agent.guards import ActionGuard
from codes.agent.inputs import AgentRequest
from codes.agent.prompts import build_messages
from codes.agent.runner import run_sample
from tests.test_agent_runner import Backend, Env, FINISH, call


ROOT = Path(__file__).resolve().parents[1]


def document():
    return {"version": 1, "source_split": "train", "examples": [{"source_id": "train_fixture",
        "payload": {"context": {}, "history": [], "request_text": "Gọi Bố",
                    "steps": [{"action": {"action": "call", "name": "phone.call",
                        "arguments": {"contact_id": "c_example"}}, "observation": {"ok": True}},
                        {"action": {"action": "finish"}}]}}]}


class DemonstrationTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "configs/agent_demonstrations_v1.json").exists(), "needs the demonstration files built from the organizer data (docs/REPRODUCE.md)")
    def test_frozen_examples_exclude_entire_development_suite(self):
        suite = json.loads((ROOT / "configs/agent_benchmark_ids.json").read_text())
        examples = load_demonstrations(ROOT / "configs/agent_demonstrations_v1.json",
                                      excluded_ids=suite["ids"])
        self.assertEqual(len(examples.source_ids), 5)
        self.assertFalse(set(examples.source_ids) & set(suite["ids"]))

    def test_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate_examples(document(), excluded_ids={"train_fixture"})

    def test_split_and_duplicate_sources_rejected(self):
        d = document()
        d["source_split"] = "public_test"
        with self.assertRaises(ValueError):
            validate_examples(d)
        d = document()
        d["examples"].append(copy.deepcopy(d["examples"][0]))
        with self.assertRaises(ValueError):
            validate_examples(d)

    def test_calls_require_observations_and_terminal_action(self):
        for mutation in ("missing_observation", "missing_finish", "extra_after_finish", "invalid_action"):
            d = document()
            steps = d["examples"][0]["payload"]["steps"]
            if mutation == "missing_observation":
                del steps[0]["observation"]
            elif mutation == "missing_finish":
                steps.pop()
            elif mutation == "extra_after_finish":
                steps.append(copy.deepcopy(steps[0]))
            else:
                steps[0]["action"]["action"] = "say"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_examples(d)

    def test_artifact_provenance_and_size_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "examples.json"
            p.write_text(json.dumps(document()))
            with self.assertRaisesRegex(ValueError, "dataset_sha256"):
                load_demonstrations(p, dataset_sha256="different")
        d = document()
        d["examples"][0]["payload"]["request_text"] = "x" * 14001
        with self.assertRaisesRegex(ValueError, "budget"):
            validate_examples(d)

    def test_payload_copies_are_detached(self):
        d = document()
        examples = validate_examples(d)
        d["examples"][0]["payload"]["request_text"] = "mutated"
        examples.to_payload()[0]["request_text"] = "also mutated"
        self.assertEqual(examples.to_payload()[0]["request_text"], "Gọi Bố")

    def test_prompt_boundaries_and_legacy_rejection(self):
        request = AgentRequest("Gọi Minh", {}, (), ())
        messages = build_messages(request, demonstrations=validate_examples(document()))
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("END_DEMONSTRATIONS", messages[0]["content"])
        self.assertEqual(messages[-1]["content"], "CURRENT_REQUEST\nGọi Minh")
        self.assertNotIn("train_fixture", messages[0]["content"])
        with self.assertRaises(ValueError):
            build_messages(request, "legacy", demonstrations=validate_examples(document()))

    def test_example_ids_do_not_ground_actual_calls(self):
        request = AgentRequest("Gọi Minh", {}, (), ({"name": "phone.call", "kind": "write",
            "parameters": {"properties": {"contact_id": {"x-ref": "contacts.contacts"}}}},))
        self.assertFalse(ActionGuard(request).check("phone.call", {"contact_id": "c_example"})["ok"])
        env = Env()
        result = run_sample("fixture", request, release=False, env_factory=lambda: env,
            backend=Backend([call("phone.call", contact_id="c_example"), FINISH]),
            guard_mode="enforce", demonstrations=validate_examples(document()))
        self.assertEqual(result.submission["tool_calls"], [])

    def test_preparation_exports_no_final_state_labels_or_audio(self):
        catalog = {"apps": [{"tools": [{"name": "sys.ask_missing_info"}, {"name": "notes.create"}]}]}
        record = {"id": "train_fixture", "context": {"installed_apps": {"notes": {"tools": ["notes.create"]}}},
            "history": [], "audio": "PRIVATE_AUDIO", "audio_text": "Ghi chú mua sữa",
            "label": {"tool_calls": [{"name": "notes.create", "arguments": {"content": "mua sữa"}}],
                      "tool_results": [{"ok": True, "id": "note_01"}], "final_state": "PRIVATE_STATE"}}
        prepared = prepare_examples([record], catalog, ["train_fixture"], excluded_ids=set(), split="train")
        encoded = json.dumps(prepared)
        self.assertNotIn("PRIVATE_STATE", encoded)
        self.assertNotIn("PRIVATE_AUDIO", encoded)
        self.assertNotIn('"label"', encoded)
        self.assertEqual(prepared["examples"][0]["payload"]["steps"][-1]["action"], {"action": "finish"})
        with self.assertRaises(ValueError):
            prepare_examples([record], catalog, ["train_fixture"], excluded_ids=set(), split="public_test")

    def test_clarification_is_terminal(self):
        d = document()
        d["examples"][0]["payload"]["steps"] = [{"action": {"action": "call",
            "name": "sys.ask_missing_info", "arguments": {"tool_name": "phone.call", "params": ["contact_id"]}},
            "observation": {"ok": True, "waiting_for_user": True}}]
        self.assertEqual(len(validate_examples(d).to_payload()[0]["steps"]), 1)


if __name__ == "__main__":
    unittest.main()
