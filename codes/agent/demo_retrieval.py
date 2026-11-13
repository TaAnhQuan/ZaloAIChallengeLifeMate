"""Per-request demonstrations retrieved from a bank of training-pool trajectories (train-only, label-free selection).

The static demonstration file shows the model the same 5 scenarios for every request. Most remaining point losses are
argument conventions of one tool (reminder wording, which optional keys gold includes, time formats), so this module
shows the training scenarios most similar to the current request instead.

- Bank: every training-pool record (``splits/train_ids.json``; never validation or development IDs), prepared by
  ``demonstrations.prepare_examples`` from its own labels (calls and their recorded results; no state files).
- Selection uses only what inference has: the request text (ASR) and the installed tool names. Similarity is TF-IDF
  cosine over lowercase words and word pairs. An example qualifies only if every tool it calls is installed now.
  Up to ``k`` examples within ``char_budget`` characters, most similar last (next to the current request).

A ``retrieval_mix`` file (``configs/agent_demonstrations_mix_v1.json``) keeps the static examples first and adds the
retrieved ones after them, so a request with no similar training scenario still sees the general examples.

    python -B -m codes.agent.demo_retrieval --prepare --output configs/agent_demonstration_bank_v1.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import unicodedata

from .demonstrations import Demonstrations, _json, prepare_examples, sha, validate_examples

ROOT = Path(__file__).resolve().parents[2]
KIND = "retrieval_bank"
MIX_KIND = "retrieval_mix"
DEFAULT_K = 4
DEFAULT_CHAR_BUDGET = 6000   # the static v1 file is ~5,600 characters, so prompt length stays about the same


def features(text: str) -> Counter:
    words = re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())
    return Counter(words + [a + " " + b for a, b in zip(words, words[1:])])


def called_tools(payload) -> frozenset:
    return frozenset(step["action"]["name"] for step in payload["steps"]
                     if step["action"].get("action") == "call" and not step["action"]["name"].startswith("sys."))


class DemonstrationBank:
    """Duck-types as demonstrations for ``prompts.build_messages``, which calls ``select(request)``."""

    def __init__(self, examples, *, k=DEFAULT_K, char_budget=DEFAULT_CHAR_BUDGET, fixed=None):
        if not examples or k < 1 or char_budget < 1:
            raise ValueError("empty bank or invalid k/budget")
        self.fixed = fixed     # static Demonstrations shown before the retrieved ones (retrieval_mix), or None
        if fixed is not None and set(fixed.source_ids) & {e["source_id"] for e in examples}:
            raise ValueError("static examples are also in the bank")
        self.examples = tuple(examples)
        self.source_ids = tuple(e["source_id"] for e in self.examples)
        self.k, self.char_budget = k, char_budget
        self.sizes = [len(_json(e["payload"])) for e in self.examples]
        self.tools = [called_tools(e["payload"]) for e in self.examples]
        counts = [features(e["payload"]["request_text"]) for e in self.examples]
        df = Counter(term for c in counts for term in c)
        n = len(counts)
        self.idf = {term: math.log((n + 1) / (d + 1)) + 1 for term, d in df.items()}
        self.vectors = [self._vector(c) for c in counts]
        self.index = {}
        for i, vector in enumerate(self.vectors):
            for term in vector:
                self.index.setdefault(term, []).append(i)

    def _vector(self, counts):
        vector = {t: (1 + math.log(c)) * self.idf[t] for t, c in counts.items() if t in self.idf}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {t: v / norm for t, v in vector.items()}

    def ranked(self, request):
        query = self._vector(features(request.request_text))
        scores = Counter()
        for term, weight in query.items():
            for i in self.index.get(term, ()):
                scores[i] += weight * self.vectors[i][term]
        installed = {tool["name"] for tool in request.tools}
        return [(score, i) for i, score in sorted(scores.items(), key=lambda kv: (-kv[1], self.source_ids[kv[0]]))
                if self.tools[i] <= installed]

    def select(self, request) -> Demonstrations:
        chosen, used = [], 0
        for score, i in self.ranked(request):
            if used + self.sizes[i] <= self.char_budget:
                chosen.append(i)
                used += self.sizes[i]
                if len(chosen) == self.k:
                    break
        if not chosen:   # nothing similar and installed: fall back to the shortest examples whose tools are installed
            installed = {tool["name"] for tool in request.tools}
            for i in sorted(range(len(self.examples)), key=lambda i: (self.sizes[i], self.source_ids[i])):
                if self.tools[i] <= installed and used + self.sizes[i] <= self.char_budget:
                    chosen.append(i)
                    used += self.sizes[i]
                    if len(chosen) == self.k:
                        break
        chosen.reverse()  # most similar last
        fixed_ids, fixed_examples = (self.fixed.source_ids, self.fixed.examples) if self.fixed is not None else ((), ())
        return Demonstrations(tuple(fixed_ids) + tuple(self.source_ids[i] for i in chosen),
                              tuple(json.loads(_json(e)) for e in fixed_examples)
                              + tuple(json.loads(_json(self.examples[i]["payload"])) for i in chosen))


def load_mix(document, *, excluded_ids=(), root=ROOT, dataset_sha256=None, catalog_sha256=None) -> DemonstrationBank:
    """Static examples first, then up to ``k`` retrieved ones within ``char_budget`` (paths relative to the repo)."""
    from .demonstrations import load_demonstrations
    if document.get("version") != 1 or set(document) - {"version", "kind", "fixed", "bank", "k", "char_budget", "note"}:
        raise ValueError("invalid retrieval_mix document")
    provenance = {"dataset_sha256": dataset_sha256, "catalog_sha256": catalog_sha256}
    fixed = load_demonstrations(Path(root) / document["fixed"], excluded_ids=excluded_ids, **provenance)
    bank = load_demonstrations(Path(root) / document["bank"], excluded_ids=excluded_ids, **provenance)
    if not isinstance(bank, DemonstrationBank) or bank.fixed is not None:
        raise ValueError("retrieval_mix bank must be a retrieval bank")
    return DemonstrationBank(bank.examples, k=document.get("k", bank.k),
                             char_budget=document.get("char_budget", bank.char_budget), fixed=fixed)


def load_bank(document, *, excluded_ids=()) -> DemonstrationBank:
    if document.get("version") != 1 or document.get("kind") != KIND or document.get("source_split") != "train":
        raise ValueError("not a version 1 training retrieval bank")
    excluded = set(excluded_ids)
    for example in document["examples"]:   # same per-example checks as the static file, including ID exclusion
        validate_examples({"version": 1, "source_split": "train", "examples": [example]}, excluded_ids=excluded)
    if len({e["source_id"] for e in document["examples"]}) != len(document["examples"]):
        raise ValueError("duplicate bank source IDs")
    return DemonstrationBank(document["examples"], k=document.get("k", DEFAULT_K),
                             char_budget=document.get("char_budget", DEFAULT_CHAR_BUDGET))


def prepare_bank(records, catalog, source_ids, *, excluded_ids):
    examples, skipped = [], Counter()
    for sid in source_ids:
        try:
            examples.extend(prepare_examples(records, catalog, [sid], excluded_ids=excluded_ids,
                                             split="train")["examples"])
        except (ValueError, KeyError) as error:
            skipped[str(error).split(":")[0]] += 1
    return examples, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--train-ids", type=Path, default=ROOT / "splits/train_ids.json")
    parser.add_argument("--exclude", type=Path, nargs="+",
                        default=[ROOT / "splits/val_ids.json", ROOT / "splits/development_ids.json"])
    parser.add_argument("--leave-out", type=Path,
                        help="ID file whose training-pool records stay out of the bank (a tuning fold run against it)")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--char-budget", type=int, default=DEFAULT_CHAR_BUDGET)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(args.data_root.resolve()) or args.output.exists():
        parser.error("choose a new output outside organizer data")
    source = args.data_root / "train/train.jsonl"
    catalog_source = args.data_root / "train/train_tools_catalog.json"
    pool = json.loads(args.train_ids.read_text(encoding="utf-8"))
    excluded = set()
    for path in args.exclude:
        excluded.update(json.loads(path.read_text(encoding="utf-8"))["ids"])
    for suite in [pool] + [json.loads(p.read_text(encoding="utf-8")) for p in args.exclude]:
        if suite.get("dataset_sha256") not in (None, sha(source)):
            parser.error("split dataset provenance differs")
    if excluded & set(pool["ids"]):
        parser.error("training pool overlaps excluded IDs")
    source_ids = pool["ids"]
    if args.leave_out:
        left_out = set(json.loads(args.leave_out.read_text(encoding="utf-8"))["ids"])
        if not left_out <= set(source_ids):
            parser.error("leave-out IDs must come from the training pool")
        source_ids = [sid for sid in source_ids if sid not in left_out]
    records = [json.loads(s) for s in source.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    examples, skipped = prepare_bank(records, json.loads(catalog_source.read_text(encoding="utf-8")), source_ids,
                                     excluded_ids=excluded)
    document = {"version": 1, "kind": KIND, "source_split": "train", "k": args.k, "char_budget": args.char_budget,
                "dataset_sha256": sha(source), "catalog_sha256": sha(catalog_source),
                "train_ids_sha256": sha(args.train_ids), "excluded_sha256": {p.name: sha(p) for p in args.exclude},
                "left_out_sha256": sha(args.leave_out) if args.leave_out else None,
                "scope": "training-pool retrieval bank; selection by request text and installed tools only",
                "examples": examples}
    load_bank(document, excluded_ids=excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Saved {len(examples)} bank examples to {args.output}; skipped {dict(skipped)}")


if __name__ == "__main__":
    main()
