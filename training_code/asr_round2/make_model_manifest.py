"""Write the per-file manifest of a fine-tuned ASR folder (see codes/agent/asr_model_manifest.py).
  python -m training_code.asr_round2.make_model_manifest --model-dir .runtime/asr-finetune/small-run1/merged \
      --run-json .runtime/asr-finetune/small-run1/run.json \
      --output .runtime/asr-finetune/round2/model_manifests/small-run1.json \
      --expect-weights-sha256 dde11b611631f654339d09b013309c70f0c62c9074c385915671e22da8675c3f
The manifest of an existing run is stored OUTSIDE its folder: a new file inside would change the folder fingerprint that
earlier recognition runs recorded. New runs may keep model_manifest.json inside their folder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codes.agent.asr_model_manifest import MANIFEST_NAME, WEIGHTS_NAME, build_manifest, verify_model_dir  # noqa: E402
from training_code.asr_round2.common import _version, write_json  # noqa: E402

BASE = ("vinai/PhoWhisper-small", "a86b604c346caf7148c37512eafe783a16420adb")
RECIPE_KEYS = ("epochs", "lr", "rank", "full_finetune", "augment", "spec_augment", "add_holdout", "effective_batch",
               "trainable_parameters", "train_clips", "holdout_clips", "base_model", "base_revision", "seed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help=f"default: <model-dir>/{MANIFEST_NAME}")
    parser.add_argument("--base-model", default=BASE[0])
    parser.add_argument("--base-revision", default=BASE[1])
    parser.add_argument("--run-json", type=Path, default=None)
    parser.add_argument("--expect-weights-sha256", default=None)
    args = parser.parse_args(argv)
    output = args.output or args.model_dir / MANIFEST_NAME
    if output.exists():
        parser.error(f"{output} exists; manifests are not overwritten")
    recipe = seeds = None
    if args.run_json:
        run = json.loads(args.run_json.read_text(encoding="utf-8"))
        recipe = {k: run.get(k) for k in RECIPE_KEYS if k in run}
        seeds = {"training": run.get("seed", 0)}
    versions = {n: _version(n) for n in ("torch", "transformers", "peft", "accelerate", "numpy")}
    manifest = build_manifest(args.model_dir, base_model=args.base_model, base_revision=args.base_revision,
                              recipe=recipe, run_json=args.run_json, seeds=seeds, versions=versions)
    got = manifest["files"][WEIGHTS_NAME]["sha256"]
    if args.expect_weights_sha256 and got != args.expect_weights_sha256:
        parser.error(f"weights sha256 {got} differs from the expected {args.expect_weights_sha256}")
    write_json(output, manifest)
    verified = verify_model_dir(args.model_dir, output)          # round trip: what we wrote must verify
    print(f"Wrote {output}\n  files {len(manifest['files'])}, parameters {verified['parameter_count']:,}, "
          f"weights sha256 {got}\n  manifest sha256 {verified['manifest_sha256']}")


if __name__ == "__main__":
    main()
