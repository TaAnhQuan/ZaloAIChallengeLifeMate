"""Freeze train-only, audio-grouped validation IDs without creating ToolEnv."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

from codes.agent.audio_inputs import make_audio_jobs, sha
from .matching import catalog_tools


ROOT = Path(__file__).resolve().parents[2]
ALGORITHM = "audio-grouped-largest-remainder-v1"


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def stratum(record, tools, app_groups):
    calls = record["label"]["tool_calls"]
    outcome = ("no_call" if not calls else "clarification" if any(
        c["name"] == "sys.ask_missing_info" for c in calls) else "single_call" if len(calls) == 1 else "multi_call")
    users = sum(t["role"] == "user" for t in record["history"])
    history = "none" if not users else "short" if users <= 3 else "medium" if users <= 7 else "long"
    primary = next((c for c in calls if tools[c["name"]].get("kind") == "write"), calls[0] if calls else None)
    app = primary["name"].split(".", 1)[0] if primary else "none"
    if primary and primary["name"] == "sys.ask_missing_info":
        app = primary["arguments"].get("tool_name", "sys").split(".", 1)[0]
    return "/".join((outcome, history, app_groups.get(app, "none")))


def audio_components(records, jobs):
    ids = [r["id"] for r in records]
    if not ids or any(not isinstance(s, str) or not s for s in ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid or duplicate source IDs")
    if [j["id"] for j in jobs] != ids:
        raise ValueError("audio jobs do not cover records in source order")
    parent = {sid: sid for sid in ids}
    owners = defaultdict(set)

    def find(sid):
        while parent[sid] != sid:
            parent[sid] = parent[parent[sid]]
            sid = parent[sid]
        return sid

    for record, job in zip(records, jobs):
        expected = [(None, record["audio"])] + [(i, t["audio"]) for i, t in enumerate(record["history"]) if t["role"] == "user"]
        if [(c["turn_index"], c["audio"]) for c in job["clips"]] != expected:
            raise ValueError("audio identity/index coverage differs")
        for clip in job["clips"]:
            digest = clip["audio_sha256"]
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid audio SHA-256")
            owners[digest].add(record["id"])
    for shared in owners.values():
        shared = sorted(shared)
        for sid in shared[1:]:
            parent[find(sid)] = find(shared[0])
    groups = defaultdict(list)
    for sid in ids:
        groups[find(sid)].append(sid)
    return sorted(groups.values(), key=lambda g: tuple(g)), owners


def quotas_for(counts, size):
    total = sum(counts.values())
    quotas = {k: n * size // total for k, n in counts.items()}
    missing = size - sum(quotas.values())
    order = sorted(counts, key=lambda k: (-(counts[k] * size % total), k))
    for k in order[:missing]:
        quotas[k] += 1
    return quotas


def select_groups(groups, strata, size, seed):
    candidates = sorted(groups, key=lambda g: tuple(g))
    random.Random(seed).shuffle(candidates)
    population = Counter(strata[sid] for g in candidates for sid in g)
    if type(size) is not int or not 0 < size < sum(population.values()):
        raise ValueError("validation size must leave a nonempty training pool")
    quotas = quotas_for(population, size)
    if all(len(g) == 1 for g in candidates):
        buckets = defaultdict(list)
        for group in candidates:
            buckets[strata[group[0]]].append(group[0])
        selected = {sid for k in buckets for sid in buckets[k][:quotas[k]]}
    else:
        # Size is exact; stratification under indivisible groups is heuristic.
        # One representative count profile per reachable size preserves subset
        # reachability, though it does not guarantee globally optimal balance.
        states = {0: (Counter(), ())}
        for i, group in enumerate(candidates):
            group_counts = Counter(strata[s] for s in group)
            for count in sorted(list(states), reverse=True):
                new_size = count + len(group)
                if new_size > size:
                    continue
                counts, chosen = states[count]
                proposal = counts + group_counts
                cost = sum(abs(proposal[k] - quotas[k] * new_size / size) for k in quotas)
                existing = states.get(new_size)
                old_cost = sum(abs(existing[0][k] - quotas[k] * new_size / size) for k in quotas) if existing else float("inf")
                if cost < old_cost:
                    states[new_size] = (proposal, chosen + (i,))
        if size not in states:
            raise ValueError("cannot select the exact validation size without splitting an audio component")
        selected = {sid for i in states[size][1] for sid in candidates[i]}
    return selected, dict(population), quotas


def build_partitions(records, catalog, jobs, *, excluded_ids, size=200, seed=0, split="train"):
    if split != "train":
        raise ValueError("validation preparation is train-only")
    groups, owners = audio_components(records, jobs)
    ids = [r["id"] for r in records]
    excluded = set(excluded_ids)
    if not excluded <= set(ids):
        raise ValueError("unknown development/example IDs")
    tools = catalog_tools(catalog)
    app_groups = {a["id"]: a.get("group", "unknown") for a in catalog["apps"]}
    strata = {r["id"]: stratum(r, tools, app_groups) for r in records}
    reserved = {sid for g in groups if set(g) & excluded for sid in g}
    eligible = [g for g in groups if not set(g) & reserved]
    chosen, population, quotas = select_groups(eligible, strata, size, seed)
    parts = {"development": [sid for sid in ids if sid in reserved],
             "validation": [sid for sid in ids if sid in chosen],
             "train": [sid for sid in ids if sid not in reserved | chosen]}
    partition_for = {sid: name for name, members in parts.items() for sid in members}
    assert len(partition_for) == len(ids)
    assert all(len({partition_for[s] for s in shared}) == 1 for shared in owners.values())
    stats = {"n_samples": len(ids), "n_clips": sum(len(j["clips"]) for j in jobs),
        "n_unique_audio_hashes": len(owners), "shared_hashes_across_samples": sum(len(v) > 1 for v in owners.values()),
        "n_audio_components": len(groups), "largest_audio_component": max(map(len, groups)),
        "requested_development_ids": sorted(excluded), "eligible_strata": population,
        "validation_target_strata": quotas,
        "partition_strata": {name: dict(Counter(strata[s] for s in members)) for name, members in parts.items()},
        "counts": {k: len(v) for k, v in parts.items()}}
    return parts, stats


def save_partitions(output, parts, stats, provenance):
    output = Path(output)
    if output.exists():
        raise ValueError("frozen split directory exists; choose a new path")
    common = {"schema_version": 1, "source_split": "train", "algorithm": ALGORITHM, **provenance}
    filenames = {"train": "train_ids.json", "validation": "val_ids.json", "development": "development_ids.json"}
    contents = {filenames[k]: encoded({**common, "partition": k, "ids": v}) for k, v in parts.items()}
    manifest = {**common, **stats, "file_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()},
        "limitations": "Exact audio duplicates grouped; semantic/paraphrase or speaker leakage not audited. Validation strata use training label metadata only, never inference inputs."}
    output.mkdir(parents=True)
    for name, raw in contents.items():
        with (output / name).open("xb") as handle:
            handle.write(raw)
    with (output / "manifest.json").open("xb") as handle:
        handle.write(encoded(manifest))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split", choices=("train",), default="train")
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--development-suite", type=Path, default=ROOT / "configs/agent_benchmark_ids.json")
    parser.add_argument("--demonstrations", type=Path, default=ROOT / "configs/agent_demonstrations_v1.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "splits")
    args = parser.parse_args(argv)
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    if output.is_relative_to(data) or output.exists():
        parser.error("choose a new split directory outside organizer data")
    source, catalog_source = data / "train/train.jsonl", data / "train/train_tools_catalog.json"
    records = [json.loads(s) for s in source.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    catalog = json.loads(catalog_source.read_text(encoding="utf-8"))
    suite, demos = json.loads(args.development_suite.read_text(encoding="utf-8")), json.loads(args.demonstrations.read_text(encoding="utf-8"))
    digest = sha(source)
    if suite["dataset_sha256"] != digest or demos["dataset_sha256"] != digest or demos["catalog_sha256"] != sha(catalog_source):
        parser.error("development/example dataset or catalog provenance differs")
    excluded = set(suite["ids"]) | {e["source_id"] for e in demos["examples"]}
    jobs = make_audio_jobs(records, data_root=data, split="train")
    parts, stats = build_partitions(records, catalog, jobs, excluded_ids=excluded, size=args.size, seed=args.seed)
    fingerprints = [(j["id"], [(c["kind"], c["turn_index"], c["audio"], c["audio_sha256"]) for c in j["clips"]]) for j in jobs]
    provenance = {"seed": args.seed, "dataset_sha256": digest, "catalog_sha256": sha(catalog_source),
        "development_suite_sha256": sha(args.development_suite), "demonstrations_sha256": sha(args.demonstrations),
        "audio_fingerprints_sha256": hashlib.sha256(encoded(fingerprints)).hexdigest(),
        "creator_sha256": sha(Path(__file__)),
        "kit_version": (data / "VERSION").read_text(encoding="utf-8").strip() if (data / "VERSION").is_file() else None}
    manifest = save_partitions(output, parts, stats, provenance)
    print(json.dumps({"output_dir": str(output), **manifest["counts"], "n_clips": stats["n_clips"],
                      "shared_hashes_across_samples": stats["shared_hashes_across_samples"]}, indent=2))


if __name__ == "__main__":
    main()
