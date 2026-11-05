# Agent conversation and JSON decoding — November 4, 2026

## Outcome and decision

Use the grounded conversation **with `--constrain-json`** for further agent
development. This preserves the action contract under tool-result feedback.
Keep `--protocol legacy` for the November 3 baseline and explicit comparisons.
The model choice remains provisional and the MVP quality gate remains open.

Gold-text strict success rises from 4/30 to 5/30. Recognized-text success remains
1/30. The main verified gain is reliable output: the grounded prompt alone had
format/truncation issues on 14 of 60 evaluations; constrained decoding has zero
on the same 60 evaluations. Semantic tool/argument selection still needs work.

This is a Qwen3.5-only protocol experiment. Qwen3 was not rerun with these changes;
the results do not establish a new ranking between the two models.

## Implementation

- `prompts.py` puts compact schemas/context in the system message, marks each
  historical turn as already applied, and puts the current request last.
- Execution instructions cover identifier lookup, missing values, unsupported
  operations, optional arguments, partial tasks before clarification, and avoiding
  repeated completed writes. These instructions are not semantic guarantees.
- Actual observations use the `tool` role. Parse/schema feedback is explicitly
  marked as controller feedback. Historical actions remain contextual text.
- `constraints.py` filters tokens against the strict call/finish JSON envelope,
  using [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer).
  It builds the tokenizer tree once and creates fresh parser state per action.
  Organizer validation remains responsible for tool/argument schemas.
- The decoder uses the model's generation end token. Qwen3.5's tokenizer reports
  248046 while the model stops on 248044. Using the tokenizer end token initially
  caused a neutral warmup to continue after valid JSON. That setup failure was
  fixed and excluded from scored results; a regression test covers it.
- Both tokenizers' IDs were checked against the pinned tokenizer files. The
  earlier unconstrained model comparison used the model's own stopping behavior
  and is unaffected by this new decoder-integration issue.
- The optional decoder uses the library's public low-level API because its older
  Transformers convenience bridge imports a module removed in Transformers 5.
  Truncated generations retain diagnostic output/token IDs and never execute.

There are no changes to the teammate's ASR or official-style scoring workstream.

## Method

Same Qwen3.5 revision, 30 frozen training IDs, gold/cached-ASR inputs, organizer
kit, greedy decoding, thinking disabled, NF4/BF16, flash SDPA/FLA, and limits as
the previous model comparison. Limits remain 8 calls, 12 attempts, 256 generated
tokens/action, 16,384 context tokens, and a 120-second development deadline.

Three configurations:

1. **Legacy:** saved November 3 results, 60 evaluations.
2. **Grounded:** revised instructions, ordering, and tool messages, 60 new evaluations.
3. **Grounded + JSON:** identical grounded prompt plus constrained decoding,
   another 60 new evaluations.

The first change bundles multiple conversation changes; it cannot identify which
individual change caused an effect. The second isolates output filtering while
keeping the grounded prompt identical. Source hashes record each run's code.
Hardware/cache state can affect timing, so these are development measurements.

These IDs were used for error analysis and prompt development. They must remain
outside future held-out validation. No public-test labels or external inference
services were used. All inference uses cached local weights.

## Quality and format results

Strict success requires exact call names/arguments as a multiset and the correct
final hash. Call F1 below is exact-call partial credit without a state gate.
These diagnostics do not implement the organizer's fuzzy matcher.

| Configuration | Text | Strict success | State match | Strict call F1 | Samples with format/truncation issues |
|---|---|---:|---:|---:|---:|
| Legacy | Gold | 4/30 | 10/30 | 25.70% | 0/30 |
| Grounded | Gold | 5/30 | 10/30 | 28.65% | 8/30 |
| Grounded + JSON | Gold | 5/30 | 9/30 | 31.08% | 0/30 |
| Legacy | ASR | 1/30 | 7/30 | 5.24% | 0/30 |
| Grounded | ASR | 1/30 | 8/30 | 11.24% | 6/30 |
| Grounded + JSON | ASR | 1/30 | 8/30 | 13.05% | 0/30 |

Grounded Gold had parse errors in seven samples and a token cap in one. Grounded
ASR had parse errors in four and token caps in three, with one overlap. JSON
filtering removes both categories in this experiment. Compared with the legacy
baseline, its benefit is preserving reliable output while using tool-role messages;
the legacy baseline already had zero format failures here.

The empty-call strict baseline remains 5/30. The final configuration matches
that baseline with gold text and trails it with ASR. A one-case gold improvement
does not establish generalization. State matches also occur for wrong read calls
or unsuccessful business actions, while exact matching can reject fuzzy-equivalent
text variants. The evaluation teammate's scorer and held-out split are still needed.

## Latency and limits

Times exclude model loading, ASR computation, and report writing. Tokenizer-tree
preparation is included in startup, not per-case time. GPU/kernel warm caches may
differ between experiments. These are RTX 5060 Laptop results, not A30 compliance.

| Configuration | Text | Median | p95 | Maximum | Cases <=28s |
|---|---|---:|---:|---:|---:|
| Legacy | Gold | 10.08s | 27.33s | 28.96s | 29/30 |
| Grounded | Gold | 8.49s | 44.01s | 50.99s | 27/30 |
| Grounded + JSON | Gold | 9.58s | 25.64s | 25.92s | 30/30 |
| Legacy | ASR | 4.84s | 17.56s | 17.66s | 30/30 |
| Grounded | ASR | 8.16s | 36.41s | 56.89s | 28/30 |
| Grounded + JSON | ASR | 9.56s | 28.83s | 35.77s | 27/30 |

JSON filtering removes the revised prompt's expensive format-repair loops, but
does not outperform every legacy timing. Mean executed ASR calls increase from
0.77 to 1.90, partly explaining the slower median. Extra activity has not produced
more fully correct ASR cases. The final ASR run has one call-limit failure; all
other final cases terminate by finish/clarification. Completed status is not task
success. Generation cancellation remains cooperative, not a hard kernel timeout.

## Verification and handoff

- All **69 unit tests pass** in the isolated agent runtime, including five optional
  grammar tests for Unicode/nested arguments, malformed shapes, truncation,
  multiple actions, and differing tokenizer/model end tokens.
- All 180 comparison records (including 120 new evaluations) were checked for
  identical IDs/data/model/decoding limits. Strict metrics were recomputed from
  actual saved call logs and the prior verified training hashes.
- Exported calls equal their recorded execution names/arguments. Every generated
  action in the final constrained runs passes the existing strict parser.
- The grounded prompt hash is identical with and without filtering. Recognized
  transcript hashes match the legacy baseline. Organizer data is unchanged.
- Raw outputs are ignored under `reports/agent-grounding-v2/` and
  `reports/agent-grounding-json/`. The verified aggregate is
  `reports/agent-protocol-review/comparison.json`. Source pulls do not include them.
- Commands, optional dependencies, and compiler setup are in
  `codes/agent/README.md` and `requirements/agent-benchmark-linux-cu128.txt`.

## Next agent step

Ground tool references against supplied history and actual tool observations,
and prevent repeated writes when no new information was obtained. Test reference
rules against training gold traces before enforcing them, so valid IDs and named
parameters are not rejected. Keep one environment per attempt and retain every
executed call. Then repeat development evaluation and use the teammate's held-out
scorer before freezing the agent or generating a public draft.
