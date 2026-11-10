"""Download a pinned base model into the project cache (HF_HOME, default .runtime/huggingface).

Tries the mirror first, then huggingface.co. The mirror currently answers with a redirect to huggingface.co that
huggingface_hub cannot always follow, so the fallback matters. Run once, online:

  python training_code/asr_finetune/download_model.py
  python training_code/asr_finetune/download_model.py --model-id vinai/PhoWhisper-small --revision <sha>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SMALL = ("vinai/PhoWhisper-small", "a86b604c346caf7148c37512eafe783a16420adb")
ENDPOINTS = ("https://hf-mirror.com", "https://huggingface.co")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=SMALL[0])
    parser.add_argument("--revision", default=SMALL[1])
    parser.add_argument("--endpoint", action="append", help="try these in order (default: mirror, then huggingface.co)")
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HOME", str(ROOT / ".runtime" / "huggingface"))
    os.environ["HF_HUB_OFFLINE"] = "0"           # this is the one online step
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import snapshot_download

    errors = []
    for endpoint in args.endpoint or ENDPOINTS:
        print(f"Downloading {args.model_id}@{args.revision[:8]} via {endpoint} into {os.environ['HF_HOME']}")
        try:
            path = Path(snapshot_download(args.model_id, revision=args.revision, endpoint=endpoint))
        except Exception as exc:                 # try the next endpoint
            errors.append(f"{endpoint}: {type(exc).__name__}: {str(exc)[:200]}")
            print(f"  failed: {errors[-1]}")
            continue
        missing = [n for n in ("config.json", "preprocessor_config.json") if not (path / n).is_file()]
        weights = [n for n in ("model.safetensors", "pytorch_model.bin") if (path / n).is_file()]
        if missing or not weights:
            errors.append(f"{endpoint}: incomplete snapshot, missing {missing or 'weights'}")
            print(f"  failed: {errors[-1]}")
            continue
        print(f"OK: {path}")
        return 0
    print("All endpoints failed:\n  " + "\n  ".join(errors), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
