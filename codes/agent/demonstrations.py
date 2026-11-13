"""Versioned, train-only example preparation; static example loading at inference.

The preparer consumes supplied labels, never app-state files. The inference
loader reads only the exported artifact and checks evaluation-ID exclusion.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .actions import FinishAction, parse_action
from .inputs import build_train_diagnostic_request


ROOT = Path(__file__).resolve().parents[2]
MAX_EXAMPLE_CHARS = 14000


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class Demonstrations:
    source_ids: tuple[str, ...]
    examples: tuple[dict, ...]

    def to_payload(self):
        return json.loads(_json(self.examples))


def validate_examples(document, *, excluded_ids=()):
    if document.get("version") != 1 or document.get("source_split") != "train":
        raise ValueError("only version 1 training demonstrations are supported")
    examples = document.get("examples")
    if not isinstance(examples, list) or not 1 <= len(examples) <= 6:
        raise ValueError("expected 1 to 6 demonstrations")
    source_ids, payloads = [], []
    for example in examples:
        if set(example) != {"source_id", "payload"}:
            raise ValueError("unexpected demonstration fields")
        sid, payload = example["source_id"], example["payload"]
        if not isinstance(sid, str) or not sid.startswith("train_") or sid in source_ids:
            raise ValueError("duplicate or invalid training source ID")
        if sid in excluded_ids:
            raise ValueError(f"demonstration overlaps evaluation/reserved ID: {sid}")
        if not isinstance(payload, dict) or set(payload) != {"context", "history", "request_text", "steps"}:
            raise ValueError("invalid demonstration payload")
        if not isinstance(payload["context"], dict) or not isinstance(payload["history"], list):
            raise ValueError("invalid demonstration context/history")
        if not isinstance(payload["request_text"], str) or not payload["request_text"].strip():
            raise ValueError("missing demonstration request")
        steps = payload["steps"]
        if not isinstance(steps, list) or not steps:
            raise ValueError("missing demonstration steps")
        for index, step in enumerate(steps):
            if not isinstance(step, dict) or "action" not in step:
                raise ValueError("invalid demonstration step")
            action = parse_action(_json(step["action"]))
            terminal = isinstance(action, FinishAction)
            if terminal:
                if set(step) != {"action"} or index != len(steps) - 1:
                    raise ValueError("finish must terminate the demonstration")
            elif set(step) != {"action", "observation"} or not isinstance(step["observation"], dict):
                raise ValueError("call demonstration requires its supplied observation")
            elif action.name == "sys.ask_missing_info":
                terminal = True
                if index != len(steps) - 1:
                    raise ValueError("clarification must terminate the demonstration")
            if index == len(steps) - 1 and not terminal:
                raise ValueError("demonstration must finish or clarify")
        source_ids.append(sid)
        payloads.append(payload)
    if len(_json(payloads)) > MAX_EXAMPLE_CHARS:
        raise ValueError("demonstration character budget exceeded")
    # A detached copy prevents later artifact mutations from changing prompts.
    return Demonstrations(tuple(source_ids), tuple(json.loads(_json(payloads))))


def prepare_examples(records, catalog, source_ids, *, excluded_ids, split):
    if split != "train":
        raise ValueError("demonstration preparation is train-only")
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("duplicate demonstration source IDs")
    indexed = {record["id"]: record for record in records}
    examples = []
    for sid in source_ids:
        record = indexed[sid]
        request = build_train_diagnostic_request(record, split=split, catalog=catalog)
        payload = request.to_payload()
        payload.pop("tools")  # Current scenario supplies the authoritative catalog.
        allowed = {tool["name"] for tool in request.tools}
        calls, results = record["label"]["tool_calls"], record["label"]["tool_results"]
        if len(calls) != len(results):
            raise ValueError("training calls/results differ in length")
        steps = []
        for call, result in zip(calls, results):
            if call["name"] not in allowed:
                raise ValueError("example uses an unavailable tool")
            steps.append({"action": {"action": "call", "name": call["name"],
                                      "arguments": call["arguments"]}, "observation": result})
        if not calls or calls[-1]["name"] != "sys.ask_missing_info":
            steps.append({"action": {"action": "finish"}})
        payload["steps"] = steps
        examples.append({"source_id": sid, "payload": payload})
    document = {"version": 1, "source_split": split, "examples": examples}
    validate_examples(document, excluded_ids=excluded_ids)
    return document


def load_demonstrations(path, *, excluded_ids=(), dataset_sha256=None, catalog_sha256=None):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("kind") == "retrieval_mix":          # static examples + per-request ones; each part checks provenance
        from .demo_retrieval import load_mix
        return load_mix(document, excluded_ids=set(excluded_ids), dataset_sha256=dataset_sha256,
                        catalog_sha256=catalog_sha256)
    for key, expected in (("dataset_sha256", dataset_sha256), ("catalog_sha256", catalog_sha256)):
        if expected is not None and document.get(key) != expected:
            raise ValueError(f"demonstration {key} differs")
    if document.get("kind") == "retrieval_bank":         # per-request selection (codes/agent/demo_retrieval.py)
        from .demo_retrieval import load_bank
        return load_bank(document, excluded_ids=set(excluded_ids))
    return validate_examples(document, excluded_ids=set(excluded_ids))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--exclude-suite", type=Path, default=ROOT / "configs/agent_benchmark_ids.json")
    parser.add_argument("--source-ids", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(args.data_root.resolve()) or args.output.exists():
        parser.error("choose a new output outside organizer data")
    source = args.data_root / "train/train.jsonl"
    catalog_source = args.data_root / "train/train_tools_catalog.json"
    suite = json.loads(args.exclude_suite.read_text(encoding="utf-8"))
    if suite["dataset_sha256"] != sha(source):
        parser.error("exclusion suite dataset provenance differs")
    document = prepare_examples([json.loads(s) for s in source.read_text(encoding="utf-8").splitlines() if s.strip()],
                                json.loads(catalog_source.read_text(encoding="utf-8")), args.source_ids,
                                excluded_ids=set(suite["ids"]), split="train")
    document.update(dataset_sha256=sha(source), catalog_sha256=sha(catalog_source),
                    excluded_suite_sha256=sha(args.exclude_suite),
                    scope="training demonstrations; exclude source IDs from all future held-out validation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(document['examples'])} training demonstrations to {args.output}")


if __name__ == "__main__":
    main()
