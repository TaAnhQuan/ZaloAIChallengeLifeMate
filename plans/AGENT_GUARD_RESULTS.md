# Agent observation guards — November 4, 2026

## Implementation and decisions

`codes/agent/guards.py` adds two optional controller checks. The benchmark accepts
`--guard-mode off|audit|enforce`, with `off` preserving earlier behavior. Audit
mode records decisions without intervention. Enforce mode returns feedback before
execution, so blocked proposals never enter the organizer's actual call log.
Official validation still runs first. Actual results update provenance only
after calls; historical calls remain observations and are never replayed.

Reference checks walk nested arguments carrying schema `x-ref`. Evidence comes
from supplied results, successful historical reference use, or explicit ID
literals in supplied text. Cross-app fields such as SMS `contact_id` are accepted
when their schema namespace is unambiguous. Generic collection labels shared
between apps remain scoped to the producing app. Failed calls do not establish
their argument IDs. Unknown IDs receive observed candidates and available read
tools as feedback; the controller does not select an entity for the model.

An identical failed write is blocked until a previously unseen observation from
its app or a referenced app arrives. Re-reading identical data and unrelated
reads do not unlock retries. Successful identical writes remain allowed:
`train_0922` deliberately redeems two coffees and `train_1447` redeems two tickets,
with points decreasing after each successful redemption. A blanket duplicate
write ban would reject these valid requests.

Keep guards optional pending measured accuracy. Provenance is not proof that an
ID is current, belongs to the intended entity, or satisfies the user's request.
Arguments without `x-ref` are outside reference coverage, including menu item
IDs and loyalty reward/program IDs in this catalog. Successful accidental
duplicates and retries with changed arguments remain possible.

## Gold compatibility audit

```bash
python3 -B -m codes.agent.audit_guards
```

This separate train-only diagnostic consumes supplied gold calls/results. It
does not create environments, read app state, or expose labels to inference.

- 1,545 samples and 1,278 annotated reference occurrences checked.
- Zero successful gold calls blocked.
- One unsuccessful gold call blocked: `train_1696` sends to `chat_6142`, which
  appears in neither history nor the preceding chat-list result. The supplied
  result says that chat ID was not found. No exception was added for this case.
- Both intentional repeated-redemption traces remain accepted.

Artifacts: ignored `reports/agent-guard-audit/{summary.json,samples.jsonl}`.
The audit records dataset/catalog hashes. This measures compatibility with
supplied observations, not task accuracy or generalization.

## Real-model comparison

Use the same Qwen3.5 revision, frozen 30 development IDs, grounded conversation,
constrained JSON, 120-second diagnostic budget and cached gold/ASR text as
`AGENT_PROTOCOL_RESULTS.md`. Add `--guard-mode enforce`; save fresh outputs in
`reports/agent-guarded/qwen35-gold` and `qwen35-asr`.

Use the GPU environment variables documented in `codes/agent/README.md`, then:

```bash
.runtime/agent-venv/bin/python -B -m codes.agent.benchmark \
  --model qwen3.5 --protocol grounded --constrain-json --guard-mode enforce \
  --text-mode gold --seconds 120 --output-dir reports/agent-guarded/qwen35-gold
.runtime/agent-venv/bin/python -B -m codes.agent.benchmark \
  --model qwen3.5 --protocol grounded --constrain-json --guard-mode enforce \
  --text-mode cached_asr --seconds 120 --output-dir reports/agent-guarded/qwen35-asr
```

Run sequentially and choose fresh output directories when reproducing.

| Configuration | Text | Strict success | State match | Strict call F1 | Blocked proposals |
|---|---|---:|---:|---:|---:|
| Grounded + JSON | Gold | 5/30 | 9/30 | 31.08% | — |
| Grounded + JSON + guards | Gold | 5/30 | 9/30 | 30.86% | 1 |
| Grounded + JSON | ASR | 1/30 | 8/30 | 13.05% | — |
| Grounded + JSON + guards | ASR | 1/30 | 8/30 | 13.38% | 2 |

All three blocked proposals use unobserved references. Gold `train_1621`
proposed `course_12345` without a course lookup. ASR `train_0325` used contact
`c_02` as a banking beneficiary; ASR `train_1621` also proposed `course_12345`.
Rejected proposals received lookup feedback. None of these samples
became a strict success. There were **zero stalled-write blocks** in these runs;
the retry rule is covered by focused tests but has no measured benefit here.

All 60 sample traces have zero parse failures and zero token-cap/execution
errors. Gold completed 30/30; ASR completed 29/30, with one call-limit failure.
Controller completion is not task correctness. Actual call logs differ from the
previous run on six gold cases and three ASR cases, despite fixed seeds and
greedy decoding. Only three cases contain guard intervention; do not attribute
every call-F1 or timing difference to the guard.

| Text | Median | p95 | Maximum | Cases <=28s |
|---|---:|---:|---:|---:|
| Gold | 10.40s | 26.29s | 27.53s | 30/30 |
| ASR | 9.08s | 27.13s | 37.64s | 29/30 |

Peak allocated model memory was about 4.13 GiB. Timing excludes ASR and model
loading, uses a 120-second diagnostic budget, and does not establish A30 or
competition deadline compliance. Hardware/cache conditions vary between runs.
The known reference-convolution fallback remains enabled as in earlier runs.

Verification recomputed metrics from actual logs and verified gold hashes for
all 60 samples, checked executed-call events against exported logs, parsed all
generated actions, and compared paired dataset/model/prompt/decoding/transcript
provenance. New source hashes match the code used for both runs. Aggregates are
in ignored `reports/agent-guarded/comparison.json`.

All **83 repository tests pass** in the agent runtime, including 14 new guard
tests for namespace isolation, cross-app evidence, history, creation results,
explicit literals, failures, retry unlocking, intentional successful repeats,
audit mode and enforcement before execution. No ASR/scorer modules were changed.

## Decision and next agent step

Keep `off` as the default and retain `audit`/`enforce` for explicit experiments.
The guards prevent specific unsupported proposals but **do not improve strict
task success** on this suite. The MVP quality gate remains open; the 30 cases
remain development data and must stay outside future held-out validation.

Next, implement a small, versioned set of tool-use demonstrations selected from
other training IDs. Cover lookup before writes, correct namespace use, completing
independent subtasks before clarification, and stopping after the requested work.
Mark examples separately from actual history, record source IDs, enforce the
existing context limit, and compare instructions alone versus demonstrations
with model/guard configuration held fixed. Do not change model and prompt in the
same experiment or tune on public-test data. Any example IDs also become
development data and must be excluded from held-out validation.

You own this agent experiment. The other member can continue ASR and official-style
scoring independently. Use the teammate's held-out scorer before freezing an MVP
configuration; these strict diagnostics do not reproduce the fuzzy matcher.
