"""Counter for ASR decodes of the frozen validation clips by candidate models (hard limit 3 in total).

State lives in reports/asr/round2/validation_looks.json. A look is identified by a key (normally the output path), so
resuming the same decode does not use up a second look; a 4th distinct key is refused.
  python -m training_code.asr_round2.validation_looks --status
  python -m training_code.asr_round2.validation_looks --consume "A parity" --key <output path>
"""
from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training_code.asr_round2.common import REPORTS, SPLITS_DIR, read_json, write_json  # noqa: E402

LIMIT = 3
DEFAULT_PATH = REPORTS / "round2" / "validation_looks.json"
PRIOR = [
    "round 1: small-run1 greedy WER on validation (reports/asr-ft-small-run1-validation.md)",
    "Phase 1 (2026-11-09): small-run1 beam-5 + 5-best decode of validation (phase1 hyp_validation.jsonl)",
    "prepare_asr + Ollama end-to-end run with small-run1 on validation (reports/validation-asr-small-ft-beam5)",
    "baseline decodes of pretrained small, pretrained medium and OpenAI Whisper-small on validation",
]


class ValidationLooksExhausted(SystemExit):
    pass


def _load(path: Path) -> dict:
    if path.is_file():
        return read_json(path)
    return {"limit": LIMIT, "prior_looks_not_counted": PRIOR, "looks": []}


def status(path: Path = DEFAULT_PATH) -> dict:
    data = _load(path)
    return {"used": len(data["looks"]), "limit": data["limit"], "looks": data["looks"]}


def consume(purpose: str, key: str, path: Path = DEFAULT_PATH, now=None) -> int:
    """Record a look and return how many are used. Same key twice counts once. A 4th key raises SystemExit."""
    data = _load(path)
    if any(look["key"] == key for look in data["looks"]):
        return len(data["looks"])
    if len(data["looks"]) >= data["limit"]:
        used = "; ".join(f'{l["n"]}: {l["purpose"]}' for l in data["looks"])
        raise ValidationLooksExhausted(
            f"VALIDATION LOOK REFUSED: all {data['limit']} looks are used ({used}). Ask the user before decoding validation again.")
    stamp = (now or datetime.datetime.now()).isoformat(timespec="seconds")
    data["looks"].append({"n": len(data["looks"]) + 1, "purpose": purpose, "key": str(key), "time": stamp})
    write_json(path, data)
    return len(data["looks"])


def validation_ids(splits_dir: Path = SPLITS_DIR) -> set[str]:
    return set(read_json(Path(splits_dir) / "val_ids.json")["ids"])


def touches_validation(sample_ids, splits_dir: Path = SPLITS_DIR) -> bool:
    return bool(set(sample_ids) & validation_ids(splits_dir))


def guard_decode(sample_ids, purpose: str, key: str, path: Path = DEFAULT_PATH, splits_dir: Path = SPLITS_DIR) -> int | None:
    """Call before decoding: consumes a look only when any sample id is a validation id."""
    if touches_validation(sample_ids, splits_dir):
        return consume(purpose, key, path)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--consume", metavar="PURPOSE")
    parser.add_argument("--key")
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    if args.consume:
        if not args.key:
            parser.error("--consume needs --key")
        print(f"validation looks used: {consume(args.consume, args.key, args.path)} of {LIMIT}")
    else:
        s = status(args.path)
        print(f"validation looks used: {s['used']} of {s['limit']}")
        for look in s["looks"]:
            print(f"  {look['n']}: {look['purpose']} [{look['key']}] {look['time']}")


if __name__ == "__main__":
    main()
