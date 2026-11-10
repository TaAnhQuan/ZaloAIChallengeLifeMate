"""codes/agent/asr_model_manifest.py: per-file manifest of a fine-tuned ASR folder, fail closed."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

from codes.agent.asr_model_manifest import (MANIFEST_NAME, build_manifest, folder_files, safetensors_param_count,
                                           sha256_file, verify_model_dir)

REVISION = "a" * 40


def write_safetensors(path, tensors=((2, 3), (4,))):
    header, offset = {}, 0
    for i, shape in enumerate(tensors):
        size = 2
        for d in shape:
            size *= d
        header[f"t{i}"] = {"dtype": "F16", "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * offset)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "model"
        self.folder.mkdir()
        write_safetensors(self.folder / "model.safetensors")
        (self.folder / "config.json").write_text("{}")
        (self.folder / "vocab.json").write_text('{"a": 1}')
        self.manifest = self.folder / MANIFEST_NAME

    def make(self, path=None, **kw):
        manifest = build_manifest(self.folder, base_model="vinai/PhoWhisper-small", base_revision=REVISION, **kw)
        (path or self.manifest).write_text(json.dumps(manifest))
        return manifest

    def test_parameter_count_comes_from_the_header(self):
        self.assertEqual(safetensors_param_count(self.folder / "model.safetensors"), 2 * 3 + 4)

    def test_build_lists_every_file_but_not_the_manifest(self):
        self.make()
        manifest = build_manifest(self.folder, base_model="m", base_revision=REVISION)
        self.assertEqual(set(manifest["files"]), {"model.safetensors", "config.json", "vocab.json"})
        self.assertEqual(manifest["parameter_count"], 10)
        self.assertEqual(manifest["files"]["config.json"]["sha256"], sha256_file(self.folder / "config.json"))

    def test_verify_accepts_an_intact_folder_and_reports_hashes(self):
        self.make()
        result = verify_model_dir(self.folder)
        self.assertEqual(result["parameter_count"], 10)
        self.assertEqual(set(result["files"]), set(folder_files(self.folder)))
        self.assertEqual(result["manifest_sha256"], sha256_file(self.manifest))

    def test_manifest_can_live_next_to_the_folder(self):
        outside = self.root / "model_manifest.json"
        self.make(outside)
        self.assertEqual(verify_model_dir(self.folder, outside)["parameter_count"], 10)
        self.assertFalse(self.manifest.exists())                       # the folder itself was not modified

    def test_changed_extra_missing_and_resized_files_are_refused(self):
        self.make()
        (self.folder / "vocab.json").write_text('{"a": 2}')
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_model_dir(self.folder)
        (self.folder / "vocab.json").write_text('{"a": 1}')
        verify_model_dir(self.folder)                                    # restored -> accepted again
        (self.folder / "stray.txt").write_text("x")
        with self.assertRaisesRegex(ValueError, "extra"):
            verify_model_dir(self.folder)
        (self.folder / "stray.txt").unlink()
        (self.folder / "config.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            verify_model_dir(self.folder)

    def test_a_different_weights_file_is_refused_even_with_the_same_size(self):
        self.make()
        blob = (self.folder / "model.safetensors").read_bytes()
        (self.folder / "model.safetensors").write_bytes(blob[:-1] + b"\1")
        with self.assertRaisesRegex(ValueError, "changed"):
            verify_model_dir(self.folder)

    def test_parameter_count_in_the_manifest_must_match_the_weights(self):
        manifest = self.make()
        manifest["parameter_count"] = 11
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "parameter count"):
            verify_model_dir(self.folder)

    def test_malformed_or_missing_manifests_are_refused(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            verify_model_dir(self.folder)
        self.manifest.write_text("{not json")
        with self.assertRaisesRegex(ValueError, "JSON"):
            verify_model_dir(self.folder)
        for bad in ({"format_version": 2}, {"format_version": 1, "files": {}},
                    {"format_version": 1, "files": {"a": {"sha256": "x", "bytes": 1}}}):
            self.manifest.write_text(json.dumps(bad))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_model_dir(self.folder)

    def test_manifest_cannot_list_itself_or_lack_a_base_revision(self):
        manifest = self.make()
        manifest["files"][MANIFEST_NAME] = {"sha256": "0" * 64, "bytes": 1}
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "itself"):
            verify_model_dir(self.folder)
        manifest = self.make()
        manifest["base_revision"] = "main"
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "revision"):
            verify_model_dir(self.folder)

    def test_build_needs_weights_and_a_commit_hash(self):
        with self.assertRaises(ValueError):
            build_manifest(self.folder, base_model="m", base_revision="main")
        (self.folder / "model.safetensors").unlink()
        with self.assertRaises(ValueError):
            build_manifest(self.folder, base_model="m", base_revision=REVISION)

    def test_run_json_link_is_recorded(self):
        run = self.root / "run.json"
        run.write_text("{}")
        manifest = build_manifest(self.folder, base_model="m", base_revision=REVISION, run_json=run)
        self.assertEqual(manifest["run_json"]["sha256"], sha256_file(run))


if __name__ == "__main__":
    unittest.main()
