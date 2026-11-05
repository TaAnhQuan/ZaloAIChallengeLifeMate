# Frozen validation and local scorer — November 5, 2026

Step 1 of `POST_ASR_UPDATE_PLAN.md` is implemented. This step runs no new LLM/ASR
inference and creates no tool environments. The existing public draft is unchanged.

## Deliverables and checks

- `codes/evaluation/matching.py`: recursive schema-aware fuzzy/exact matching,
  one-to-one maximum matching, state-gated F1 and separate strict diagnostics.
- `codes/evaluation/score.py`: train-only saved-prediction scoring, strict input
  coverage/JSON, verified replay provenance, optional trace/status validation,
  analytical empty-call baseline and an explicitly labeled gold identity check.
- `codes/evaluation/splits.py`: audio-connected grouping, development exclusion,
  seeded stratification, immutable partition files and fingerprint provenance.
- `configs/lifemate_scoring_spec.json`: official source metadata and explicit
  assumptions for version `lifemate-local-approx-v1`.
- `splits/{train_ids,val_ids,development_ids,manifest}.json`: frozen partitions.

The official public Evaluation content was retrieved through the portal's
read-only config endpoint, with its update identifier and response checksum
recorded. Its core rules are summarized and linked in
`codes/evaluation/README.md`. No executable organizer matcher was supplied in the
checkout; tokenization, argument presence/types, array ordering and empty-gold
hash handling remain documented **local approximation choices**.

## Partition result

All 5,036 current/history training WAVs were hashed; every hash is distinct.
The 30 development IDs and five example-source IDs are excluded from validation.
Seed 0 produces:

| Partition | Records |
|---|---:|
| Training pool | 1,310 |
| Frozen validation | 200 |
| Reserved development/examples | 35 |
| Total | 1,545 |

The generator uses outcome/history/primary-app-group strata. With singleton
audio groups, all proportional largest-remainder quotas are satisfied exactly
across 76 selected strata. No exact audio hash crosses partitions.

| Validation outcome | Cases |
|---|---:|
| No call | 15 |
| Clarification | 26 |
| Single call | 38 |
| Multiple calls | 121 |

History buckets contain 67 no-history, 93 short (1–3 user turns), 25 medium
(4–7) and 15 long (8+) cases. The validation empty-call score is therefore
7.5/100 analytically, not the development suite's 16.67/100. Scores on these
different suites are not directly comparable.

Reproduction from the independent preflight fingerprints yields exactly the
same IDs and metadata. Dataset/catalog, source and partition-file hashes match.
The frozen generator refuses overwrite. Audio grouping does not establish
semantic/speaker independence, and broad runtime/compatibility audits predate
freezing. Keep this a model-selection validation set, not a claimed blind final
test. Do not add its IDs to examples, retrieval or training.

Ignored audit artifacts:
`reports/validation-preflight/{audio_fingerprints.json,summary.json,split_verification.json}`.

## Scoring sanity check and historical development scores

Gold identity scores **100/100 on all 1,545 train cases**, including 3,541 calls,
using previously verified expected hashes. This is a matcher/data compatibility
check, **not agent performance**, and it does not establish organizer equivalence.

Four saved 30-case runs were rescored without executing/replaying calls:

| Historical Qwen3.5 configuration | Text | Local approximate score /100 | Strict success |
|---|---|---:|---:|
| Grounded + JSON + guards | Gold | 24.44 | 5/30 |
| Same | Legacy cached ASR | 9.33 | 1/30 |
| Same + five demonstrations | Gold | 25.63 | 6/30 |
| Same + demonstrations | Legacy cached ASR | 12.67 | 3/30 |

These are the original development cases and original cached inputs, not the new
validation set or updated-ASR baseline. This is a change of measurement, not a
new model improvement. Per-case strict F1, strict success and state match agree
exactly with the earlier reports. The ASR development scores remain below their
16.67/100 empty-call baseline under this local metric.

Actual saved submissions were extracted unchanged from traces; input/report
hashes and source trace/manifest provenance are retained. The scorer checks
trace/submission agreement and counts unsuccessful calls; no failed call is
dropped. Ignored outputs are under `reports/scoring-v1/`, including the four
summaries, `comparison.json`, input provenance and gold identity report.

## Tests and implementation limits

The full suite runs **175 tests: 174 pass, one optional LangChain demo test is
skipped**. Twenty-eight new tests cover fuzzy threshold strictness, Unicode,
token multiplicity/punctuation, maximum-matching traps, duplicate/reordered calls,
hash/empty/clarification cases, numeric types, nested annotations, exact audio
groups, development exclusion, impossible group sizes, frozen-file protection,
train-only scoring, replay/ID/catalog provenance, complete prediction coverage,
non-finite/duplicate JSON, trace mismatches and deadline visibility.

Tests and real self-checks require no environment-state files. The scorer reads
train labels only in the evaluation process and does not enter the inference
interface. Existing public `submission.jsonl` retains checksum
`abacb5561fa1d275de0a09b566140bc071a2b133e974fe9952d996a63f54099b`.

At this scoring milestone, no predictions had yet been generated for the new
200-case validation set. The later completed baseline is in
`PAIRED_VALIDATION_BASELINE.md` (35.96 gold / 15.87 fresh-ASR local score).
No public score is inferred. Deadlines and call-limit statuses are reported
separately from quality; controller timing alone does not establish end-to-end
30-second compliance.

## Follow-up implementation

The recognition and paired-baseline work below is now complete; see
`VERIFIED_ASR_VALIDATION.md` and `PAIRED_VALIDATION_BASELINE.md`. The next active
phase is the complete sample budget in `POST_ASR_UPDATE_PLAN.md`.

Generate recognition for these 200 IDs with the updated sample-oriented ASR
worker, pinned settings, fixed clip order/batching, cache disabled and complete
audio provenance. Add the verified-recognition benchmark adapter and frozen-ID
input support, then evaluate the fixed agent on gold and recognized text with
the new scorer. The legacy cache mode must not silently substitute for missing
verified recognition. Keep model/prompt changes out of this baseline run.
