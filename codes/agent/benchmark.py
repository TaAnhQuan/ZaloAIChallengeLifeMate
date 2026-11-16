"""Paired TRAIN-ONLY development benchmark; strict diagnostics, not official F1.

Uses existing replay hashes as evaluation-only ground truth. No app-state files
are accessed here. Gold text is explicitly diagnostic; ASR mode uses saved text.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from .inputs import build_request, build_train_diagnostic_request
from .argument_policy import ArgumentPolicy
from .free_text_policy import FreeTextPolicy
from .id_selection import IdCues, IdLookupPolicy, MODES as ID_MODES
from .exclusion_check import MODES as EXCLUSION_MODES
from .clarification_policy import ClarificationPolicy
from .runner import Limits, run_sample
from .guards import GUARD_MODES
from .demonstrations import load_demonstrations
from .runtime import load_runtime
from .prompts import PROTOCOLS, build_messages
from .backend_select import add_backend_arguments, select_backend


ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_suite(records, size=30, seed=0):
    if size < 6 or size > len(records):
        raise ValueError("suite size must be at least six and no larger than the dataset")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    categories = {
        "no_call": lambda r: not r["label"]["tool_calls"],
        "clarification": lambda r: any(c["name"] == "sys.ask_missing_info" for c in r["label"]["tool_calls"]),
        "single_call": lambda r: len(r["label"]["tool_calls"]) == 1,
        "multi_call": lambda r: len(r["label"]["tool_calls"]) >= 2,
        "history": lambda r: bool(r["history"]) and bool(r["label"]["tool_calls"]),
        "long_history": lambda r: len(r["history"]) >= 6,
    }
    selected, groups = {}, {}
    for category, predicate in categories.items():
        ids = []
        for record in shuffled:
            if record["id"] not in selected and predicate(record):
                selected[record["id"]] = record
                ids.append(record["id"])
                if len(ids) >= size // 6:
                    break
        groups[category] = ids
    for record in shuffled:
        if len(selected) >= size:
            break
        selected.setdefault(record["id"], record)
    return {"ids": list(selected), "selection_groups": groups, "seed": seed,
            "scope": "exploratory stratified train suite; not a population estimate or held-out score"}


def strict_metrics(prediction, gold_calls, expected_hash):
    """Exact-argument multiset matching. Free-text variants may be penalized.

    JSON encoding preserves bool/int distinctions; object key order is ignored.
    This intentionally does not duplicate the teammate's official/fuzzy scorer.
    """
    calls = prediction["tool_calls"] if prediction else []
    encode = lambda call: json.dumps(call, ensure_ascii=False, sort_keys=True, allow_nan=False)
    predicted, gold = Counter(map(encode, calls)), Counter(map(encode, gold_calls))
    matches = sum((predicted & gold).values())
    exact = predicted == gold
    state = prediction is not None and prediction["state_hash"] == expected_hash
    f1 = 2 * matches / (len(calls) + len(gold_calls)) if calls or gold_calls else 1.0
    return {"state_match": state, "exact_calls": exact, "strict_calls_and_state": state and exact,
            "strict_call_f1": f1, "n_predicted": len(calls), "n_gold": len(gold_calls)}


def summarize(rows):
    times = sorted(row["elapsed_seconds"] for row in rows)
    n = len(rows)
    return {"n": n, **{key: sum(row[key] for row in rows) / n for key in
                          ("state_match", "exact_calls", "strict_calls_and_state", "strict_call_f1")},
            "completed": sum(row["status"] == "completed" for row in rows),
            "empty_baseline_strict_success": sum(row.get("empty_baseline_strict_success", False) for row in rows) / n,
            "terminations": dict(Counter(row["termination_reason"] for row in rows)),
            "within_28s": sum(t <= 28 for t in times),
            "strict_success_completed_within_28s": sum(
                row["strict_calls_and_state"] and row["status"] == "completed"
                and row["elapsed_seconds"] <= 28 for row in rows),
            "latency_p50": statistics.median(times),
            "latency_p95": times[min(n - 1, int(n * .95))], "latency_max": max(times)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--model", choices=("qwen3", "qwen3.5"))
    parser.add_argument("--text-mode", choices=("gold", "cached_asr", "verified_asr", "patched"), default="gold")
    parser.add_argument("--recognition-run", type=Path)
    parser.add_argument("--patched-transcripts", type=Path,
                        help="EXPERIMENTAL with --text-mode patched: request texts with some tokens replaced by gold")
    parser.add_argument("--number-hints", action="store_true",
                        help="EXPERIMENTAL, default off: add deterministic number/time readings to the final user message")
    parser.add_argument("--allow-experimental", action="store_true",
                        help="required for --text-mode patched; the run is labelled experimental and never a submission")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="grounded")
    parser.add_argument("--guard-mode", choices=GUARD_MODES, default="off")
    parser.add_argument("--constrain-json", action="store_true")
    add_backend_arguments(parser)
    parser.add_argument("--demonstrations", type=Path)
    parser.add_argument("--size", type=int, default=30)
    parser.add_argument("--suite", type=Path, default=ROOT / "configs/agent_benchmark_ids.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--limit", type=int)
    kernels = parser.add_mutually_exclusive_group()
    kernels.add_argument("--kernel-profile", type=Path)
    kernels.add_argument("--kernel-warmup", action="store_true",
                         help="pin the linear-attention kernels after a neutral warm-up on this GPU (release behaviour)")
    parser.add_argument("--prefix-cache", action="store_true",
                        help="reuse the prompt's KV cache across the turns of a sample (speed only; default off)")
    parser.add_argument("--precision", choices=("nf4", "bf16"), default="nf4",
                        help="LLM weights: nf4 (default, 4-bit) or bf16 (unquantized; needs a >= 16 GB GPU)")
    parser.add_argument("--argument-policy", type=Path)
    parser.add_argument("--clarification-policy", type=Path)
    parser.add_argument("--free-text-policy", type=Path,
                        help="default off: strip leading command stems from short free-text arguments (configs/free_text_policy_v1.json)")
    parser.add_argument("--id-cues", type=Path,
                        help="ID-row ranker gate and lexicon (configs/id_selection_v1.json); needed by --id-candidates and --id-consistency")
    parser.add_argument("--id-candidates", action="store_true",
                        help="default off: after a list lookup, hint which rows match the request (Q4)")
    parser.add_argument("--id-lookup-policy", type=Path,
                        help="default off: tell the model to list before writing for tools gold always looks up first (configs/id_lookup_policy_v1.json)")
    parser.add_argument("--id-consistency", choices=ID_MODES, default="off",
                        help="default off: audit or give feedback when the chosen ID row matches the request worse than another row")
    parser.add_argument("--exclusion-check", choices=EXCLUSION_MODES, default="off",
                        help="default off: audit or block writes the request excluded (bills over a limit, rooms with AC on, negated devices) (Q6)")
    parser.add_argument("--contact-canonical", action="store_true",
                        help="default off: capitalise contact queries and re-search with the stored name")
    parser.add_argument("--date-hints", action="store_true",
                        help="default off: add calendar dates for relative day words (mai, thứ X tuần sau)")
    parser.add_argument("--ask-when-ambiguous", action="store_true",
                        help="default off: prompt rule to ask which item when several listed items fit the request")
    parser.add_argument("--contact-recovery", action="store_true",
                        help="default off: after an empty contact search, list contacts and re-search the closest name")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not args.prepare and (args.text_mode in ("verified_asr", "patched")) != (args.recognition_run is not None):
        parser.error("--recognition-run is required exclusively with --text-mode verified_asr or patched")
    if not args.prepare and (args.text_mode == "patched") != (args.patched_transcripts is not None):
        parser.error("--patched-transcripts is required exclusively with --text-mode patched")
    if args.text_mode == "patched" and not args.allow_experimental:
        parser.error("--text-mode patched is an experiment that reads gold-derived text; add --allow-experimental")
    records_path = ROOT / "data/train/train.jsonl"
    records = read_jsonl(records_path)
    if args.prepare:
        if args.suite.exists():
            parser.error("suite already exists; preserve frozen ids or choose a different path")
        suite = {**select_suite(records, args.size), "dataset_sha256": sha(records_path)}
        args.suite.parent.mkdir(parents=True, exist_ok=True)
        args.suite.write_text(json.dumps(suite, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Frozen {len(suite['ids'])} training ids in {args.suite}")
        return
    if not args.model or not args.output_dir:
        parser.error("--model and --output-dir are required for inference")
    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT / "data"):
        parser.error("output must be outside organizer data")
    if output.exists() and any(output.iterdir()):
        parser.error("use a fresh output directory to preserve previous results")
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    if suite["dataset_sha256"] != sha(records_path):
        parser.error("frozen suite dataset changed")
    replay_summary = json.loads((ROOT / "reports/gold-replay/summary.json").read_text(encoding="utf-8"))
    if replay_summary["records_sha256"] != sha(records_path):
        parser.error("gold replay dataset provenance differs")
    hashes = {r["id"]: r["expected_state_hash"] for r in read_jsonl(ROOT / "reports/gold-replay/samples.jsonl")
              if r["passed"]}
    indexed = {record["id"]: record for record in records}
    if (not isinstance(suite.get("ids"), list) or not suite["ids"] or
            any(not isinstance(sid, str) or sid not in indexed for sid in suite["ids"]) or
            len(suite["ids"]) != len(set(suite["ids"]))):
        parser.error("suite IDs must be unique and present in train")
    ids = suite["ids"][:args.limit] if args.limit else suite["ids"]
    if not ids or len(ids) != len(set(ids)):
        parser.error("empty or duplicate suite ids")
    catalog_path = ROOT / "data/train/train_tools_catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if "catalog_sha256" in suite and suite["catalog_sha256"] != sha(catalog_path):
        parser.error("frozen suite catalog changed")
    if suite.get("source_split", "train") != "train":
        parser.error("benchmark accepts train selections only")
    demonstrations = None
    if args.demonstrations:
        if args.protocol != "grounded":
            parser.error("demonstrations require --protocol grounded")
        demonstrations = load_demonstrations(args.demonstrations, excluded_ids=suite["ids"],
            dataset_sha256=sha(records_path), catalog_sha256=sha(catalog_path))
    transcript_provenance = {}
    verified_requests = {}
    if args.text_mode in ("verified_asr", "patched"):
        from .recognition import load_recognition
        # Validate the whole frozen selection even when --limit previews a subset.
        verified_requests, recognition_rows, transcript_provenance = load_recognition(args.recognition_run,
            data_root=ROOT / "data", split="train", ids_file=args.suite)
        if args.text_mode == "patched":
            from .patched_text import load_patched, patched_requests
            from .recognition import selected_inputs
            selected, _, _ = selected_inputs(ROOT / "data", "train", args.suite)
            patched = load_patched(args.patched_transcripts)
            verified_requests = patched_requests(selected, catalog, recognition_rows, patched, data_root=ROOT / "data")
            transcript_provenance = {**transcript_provenance, "experimental": "patched request text",
                                     "patched_sha256": sha(args.patched_transcripts)}
    if args.text_mode == "cached_asr":
        final_path, history_path = ROOT / "asr_output/train_final.jsonl", ROOT / "asr_output/train_history.jsonl"
        final = {r["id"]: r["text"] for r in read_jsonl(final_path)}
        history = {(r["id"], r["turn_index"]): r["text"] for r in read_jsonl(history_path)}
        transcript_provenance = {"final_sha256": sha(final_path), "history_sha256": sha(history_path),
                                 "limitation": "existing final cache lacks release ASR provenance; development only"}
    # Build all model-facing requests before loading models or environments.
    requests = {}
    for sid in ids:
        record = indexed[sid]
        if sid not in hashes:
            parser.error(f"missing verified expected hash for {sid}")
        if args.text_mode == "gold":
            requests[sid] = build_train_diagnostic_request(record, split="train", catalog=catalog)
        elif args.text_mode in ("verified_asr", "patched"):
            requests[sid] = verified_requests[sid]
        else:
            texts = {i: history[(sid, i)] for i, turn in enumerate(record["history"]) if turn["role"] == "user"}
            requests[sid] = build_request(record, request_text=final[sid], history_text=texts, catalog=catalog)
    runtime = load_runtime(ROOT / "data", "train")
    backend = select_backend(args)
    argument_policy = ArgumentPolicy.load(args.argument_policy) if args.argument_policy else None
    clarification_policy = ClarificationPolicy.load(args.clarification_policy) if args.clarification_policy else None
    free_text_policy = FreeTextPolicy.load(args.free_text_policy) if args.free_text_policy else None
    id_cues = IdCues.load(args.id_cues) if args.id_cues else None
    id_lookup_policy = IdLookupPolicy.load(args.id_lookup_policy) if args.id_lookup_policy else None
    if (args.id_candidates or args.id_consistency != "off") and id_cues is None:
        parser.error("--id-candidates and --id-consistency need --id-cues")
    initial_prompt_tokens = {}
    for sid, request in requests.items():
        messages = build_messages(request, args.protocol, demonstrations=demonstrations, number_hints=args.number_hints,
                                  date_hints=args.date_hints, ask_when_ambiguous=args.ask_when_ambiguous)
        prompt = backend.tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        count = len(backend.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        initial_prompt_tokens[sid] = count
        if count + Limits().max_new_tokens > backend.context_limit:
            parser.error(f"initial context overflow for {sid}: {count}; no sample environments created")
    # Same neutral non-dataset warmup for both models. Not counted as a sample.
    backend.generate([{"role": "user", "content": 'Reply only with {"action":"finish"}.'}],
                     max_new_tokens=64, deadline=time.monotonic() + 120)
    backend.generations.clear()
    output.mkdir(parents=True, exist_ok=True)
    provenance = {**backend.provenance, "text_mode": args.text_mode, "experimental": args.text_mode == "patched",
                  "number_hints": args.number_hints,
                  "contact_canonical": args.contact_canonical,
                  "contact_recovery": args.contact_recovery,
                  "date_hints": args.date_hints,
                  "ask_when_ambiguous": args.ask_when_ambiguous,
                  "suite_sha256": sha(args.suite),
                  "protocol": args.protocol,
                  "guard_mode": args.guard_mode,
                  "kernel_profile_sha256": sha(args.kernel_profile) if args.kernel_profile else None,
                  "kernel_warmup": args.kernel_warmup, "prefix_cache": args.prefix_cache,
                  "argument_policy_sha256": sha(args.argument_policy) if args.argument_policy else None,
                  "clarification_policy_sha256": sha(args.clarification_policy) if args.clarification_policy else None,
                  "free_text_policy_sha256": sha(args.free_text_policy) if args.free_text_policy else None,
                  "id_cues_sha256": sha(args.id_cues) if args.id_cues else None,
                  "id_lookup_policy_sha256": sha(args.id_lookup_policy) if args.id_lookup_policy else None,
                  "id_candidates": args.id_candidates, "id_consistency": args.id_consistency,
                  "exclusion_check": args.exclusion_check,
                  "initial_prompt_tokens": initial_prompt_tokens,
                  "demonstrations": ({"sha256": sha(args.demonstrations),
                                      "source_ids": list(demonstrations.source_ids)}
                                     if demonstrations is not None else None),
                  "ids": ids,
                  "dataset_sha256": sha(records_path), "catalog_sha256": sha(catalog_path),
                  "transcripts": transcript_provenance, "sample_budget_seconds": args.seconds,
                  "scope": suite.get("scope", "frozen train validation; local diagnostics"), "metric": "strict diagnostics, not official fuzzy F1",
                  "timing": "prebuilt text; excludes ASR and model load; controller/generation/tools included"}
    provenance["source_sha256"] = {name: sha(Path(__file__).parent / name)
                                    for name in ("backend.py", "backend_select.py", "benchmark.py", "runner.py", "inputs.py", "actions.py", "prompts.py", "constraints.py", "guards.py", "demonstrations.py", "demo_retrieval.py", "argument_policy.py", "free_text_policy.py", "id_selection.py", "exclusion_check.py", "clarification_policy.py", "contact_resolution.py", "date_hints.py", "kernel_profile.py")}
    (output / "manifest.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows = []
    for i, sid in enumerate(ids, 1):
        backend.torch.cuda.reset_peak_memory_stats()
        offset = len(backend.generations)
        initial_hashes = []
        def env_factory():
            if initial_hashes:
                raise RuntimeError("sample environment may be constructed only once")
            env = runtime.ToolEnv("train", sid, root=ROOT / "data")
            initial_hashes.append(env.get_state_hash())
            return env
        result = run_sample(sid, requests[sid], backend=backend,
                            env_factory=env_factory,
                            limits=Limits(seconds=args.seconds), protocol=args.protocol,
                            guard_mode=args.guard_mode, demonstrations=demonstrations,
                            release=backend.is_production, number_hints=args.number_hints,
                            argument_policy=argument_policy, clarification_policy=clarification_policy,
                            free_text_policy=free_text_policy, id_cues=id_cues,
                            id_candidates=args.id_candidates, id_lookup_policy=id_lookup_policy,
                            id_consistency=args.id_consistency, exclusion_check=args.exclusion_check,
                            contact_canonical=args.contact_canonical, contact_recovery=args.contact_recovery,
                            date_hints=args.date_hints, ask_when_ambiguous=args.ask_when_ambiguous)
        metrics = strict_metrics(result.submission, indexed[sid]["label"]["tool_calls"], hashes[sid])
        row = {"id": sid, **metrics, "status": result.status, "termination_reason": result.termination_reason,
               "elapsed_seconds": result.elapsed_seconds, "attempts": result.attempts, "error": result.error,
               "peak_allocated_gib": backend.torch.cuda.max_memory_allocated() / 2**30,
               "generations": backend.generations[offset:]}
        row["empty_baseline_strict_success"] = bool(initial_hashes) and strict_metrics(
            {"tool_calls": [], "state_hash": initial_hashes[0]},
            indexed[sid]["label"]["tool_calls"], hashes[sid])["strict_calls_and_state"]
        rows.append(row)
        with (output / "samples.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        with (output / "traces.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
        summary = {**summarize(rows), "provenance": provenance,
                   "peak_allocated_gib": max(r["peak_allocated_gib"] for r in rows)}
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{args.model} {args.text_mode} {i}/{len(ids)} {sid}: strict={metrics['strict_calls_and_state']} "
              f"state={metrics['state_match']} {result.termination_reason} {result.elapsed_seconds:.2f}s", flush=True)


if __name__ == "__main__":
    main()
