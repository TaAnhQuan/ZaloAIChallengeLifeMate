# Q4: ID selection (narrow the choice, require lookups, check consistency)

## Context

The 200-case baseline (`reports/policy-ab-v1/wsl3060-release-baseline`, 38.79 on the RTX 3060) loses 24.2 points to
"right tool, wrong arguments"; the largest kind is **wrong IDs: 17 samples** (bills, transfers, subscriptions, flights,
chores, locks, ...). Reading their traces gave two causes:

- **A (11 samples): lookup done, wrong row picked.** The correct ID was in the tool result the model had just seen
  (`train_1187`: "cancel the 500k plan" -> `sub_821` at 59,000 instead of `sub_914` at 500,000; `train_1079`: "nearest
  flight" -> the later booking).
- **B (6 samples): no lookup, or the ID came from an older history turn** (`train_1159` cancelled `sub_120` from history;
  `train_1415`, `train_1583` took another history ID).
- The guard ([guards.py](codes/agent/guards.py)) only rejects IDs *never seen anywhere* (`reference_not_observed`);
  history IDs and any listed row pass, so a wrong-but-seen ID is accepted. Nothing checks the row against the request.
- Pool facts (`splits/train_ids.json`, 1,005 gold calls to the 58 write tools with ID args): 635 have a read of the same
  app earlier in the gold sequence, but per tool it varies (`bill_payment.pay` 82/87, `banking.transfer` 72/74,
  `smart_home.light_set` 98/111, `chat_ott.send_message` 51/64, `door_lock.set_lock` 19/25, `sms.send` 1/67,
  `phone.call` 2/30, `ewallet.transfer` 1/29) so the lookup rule has to be per tool, learned from the pool.

Goal: three opt-in pieces, each off by default, A/B-tested on the same machine against the 38.79 baseline with
per-sample attribution. Ceiling is the 17 samples (about +5 to +6 points); expected about half of that.
Rules come from the training pool only (CLAUDE.md); validation only measures.

## Design

New module `codes/agent/id_selection.py` (one `IdSelector` per sample, like `ActionGuard`):

1. **Row store.** `observe(name, args, result)` records rows (dicts with an `id`) from read results *in this run*, with the
   namespace from `x-ref` (reuse `_reference_fields` / `_collect` ideas from guards.py; history rows tracked separately,
   labelled `history`).
2. **Candidate ranker** `rank(request_text, rows)` - deterministic cues, no labels:
   - amount: numbers in the request (reuse `codes/vi_text` number parsing) equal to a numeric field of a row;
   - date: request date words (reuse `codes/agent/date_hints.py` + current_time) vs row date fields;
   - superlatives ("đắt hơn", "rẻ nhất", "gần nhất", "sớm nhất", "mới nhất") -> argmax/argmin over price/date fields;
   - name overlap: accent-folded token overlap between request and row string fields (name, merchant, title).
   Returns ordered candidates with a score and a clear-winner flag (margin over the runner-up).
3. **(a) Narrow the choice** - flag `id_candidates`: after a read result, if a clear winner exists, append a short
   `CONTROLLER_HINT` block to the tool message ("rows matching the request: id=sub_914 (price 500000) ..."). A hint, not a
   filter: the model still decides, the list stays visible (lower regression risk than hiding rows).
4. **(b) Lookup for ID-writes** - file `configs/id_lookup_policy_v1.json`, built from the pool by
   `codes/evaluation/id_lookup_policy_build.py` (new, like `argument_policy_v3_build.py`): tools where gold did a same-app
   read before the write in >= 85% of >= 10 calls, with the read tool to use (most common preceding read with no required
   params; reuse `ActionGuard._lookup_tools`). Controller behaviour when the model proposes such a write and no read of that
   app ran in this run: send `CONTROLLER_FEEDBACK` naming the lookup tool (cheapest, one model turn) - same pattern as the
   guard's feedback. Evidence counts stored in the file (`rule_evidence`). Not a silent extra call: an unneeded read costs
   call F1.
5. **(c) Consistency check** - flag `id_consistency` = `off | audit | feedback`: when the model proposes an ID-write, look up the
   chosen row; if another candidate is a clear winner and the chosen row scores clearly lower, in `audit` mode only log a
   trace event `id_consistency`; in `feedback` mode send `CONTROLLER_FEEDBACK` (chosen row, matching row, which cue) and let the
   model re-select once per tool per sample. No automatic substitution in v1.
6. Wiring (follow the Q2/Q3 pattern): `run_sample(..., id_selection=None)` hook points in
   [runner.py](codes/agent/runner.py) - `observe` next to `guard.observe` (l.177), hint appended where `tool_message` is built
   (l.219), lookup + consistency checks right after the guard check (l.156-162); [benchmark.py](codes/agent/benchmark.py) flags
   `--id-candidates`, `--id-lookup-policy FILE`, `--id-consistency MODE`; manifest sha of the new files and source-hash list.
   `configs/release_agent_v1.json` stays untouched (only minhnk7 edits it); `release_config.py` gets the keys later.

## Steps

1. Save this plan as `plans/agent/Q4_ID_SELECTION.md` and link it from `plans/README.md` (CLAUDE.md rule). Do not tick boxes
   or commit; the user decides.
2. Offline evidence first (no GPU, train pool only, a separate process per split): `codes/evaluation/id_selection_eval.py`
   replays each pool gold sequence through the ToolEnv to get the real list results, then measures per tool how often the
   ranker's clear winner equals the gold ID (coverage, precision) and how often it would warn on a correct choice (false
   alarms). Gate: precision >= 0.9 on fired cases, otherwise that cue is dropped.
3. Implement `id_selection.py`, the build script, config, runner/benchmark wiring.
4. Unit tests (`tests/test_id_selection.py`): ranker cues (amount, superlative, name, date), row store (run vs history),
   lookup rule, consistency audit/feedback, one re-select per tool, runner hooks with scripted backends, no-flag = unchanged
   behaviour, pool-gold is never flagged as inconsistent (skip if the replay rows are absent).
5. Replay the 17 baseline ID samples with a `--ids-file` subset on the RTX 3060 (WSL, `vrun.sh`) to check each piece fires;
   then the 200-case A/B runs with the same kernel profile as the baseline: run 1 `id_candidates`, run 2 + lookup policy,
   run 3 + `id_consistency feedback` (audit first). Attribute per sample (changed score vs trace event fired); deadline noise
   is about +-1 point per run, so only per-sample causes count.
6. Write results into the plan file (tables like Q2) with a verdict; hand `minhnk7` the flag set for the combined run.

## Critical files

- New: `codes/agent/id_selection.py`, `codes/evaluation/id_lookup_policy_build.py`, `codes/evaluation/id_selection_eval.py`,
  `configs/id_lookup_policy_v1.json`, `tests/test_id_selection.py`, `plans/agent/Q4_ID_SELECTION.md`.
- Edit: `codes/agent/runner.py`, `codes/agent/benchmark.py` (both CRLF - edit with the pattern-checked Python scripts used for
  Q2), `plans/README.md`.
- Reuse: `ActionGuard._lookup_tools` / `reference_values` (guards.py), `feedback_message` / `tool_message` (prompts.py),
  `codes/vi_text/hints.py`, `codes/agent/date_hints.py`, `argument_policy_v3_build.build/sha` pattern, `vrun.sh`.

## Verification

- `python -B -m unittest tests.test_id_selection tests.test_agent_runner tests.test_agent_guards` pass; full suite no new failures
  (known pre-existing: 14 POSIX `pass_fds` errors on Windows).
- Offline pool evaluation numbers recorded (coverage, precision, false-alarm rate per tool).
- With all flags off the 200-case result is byte-identical in behaviour (unit test + same-trace check on a few samples).
- A/B on the RTX 3060 vs `wsl3060-release-baseline` (38.79); per-sample table of changed scores with cause; adopt only changes
  with replicated, attributable gains and no regression traced to a rule.

## Risks

- A wrong hint or feedback can push the model off a correct choice (mitigation: audit mode first, precision gate, one retry).
- Feedback turns cost about 4 s each and the baseline already hits the 28 s deadline on 22 cases; measure stop counts.
- Group B history-ID cases (train_1159: gold itself used the history ID without a lookup) may not be fixable by a lookup rule.
- Cues are Vietnamese-text heuristics and may not generalise to the test set; keep them few and pool-validated.

## Implemented (Nov 15, 2026)

All three pieces are opt-in flags, off by default; `configs/release_agent_v1.json` is not changed.

| Piece | Flag | Files |
|---|---|---|
| Row ranker, hint after a list read | `--id-cues configs/id_selection_v1.json --id-candidates` | `codes/agent/id_selection.py`, `codes/evaluation/id_selection_build.py` |
| Lookup for ID-writes | `--id-lookup-policy configs/id_lookup_policy_v1.json` | `codes/evaluation/id_lookup_policy_build.py` |
| Consistency check | `--id-cues ... --id-consistency audit\|feedback` | same module; trace events `id_hint`, `id_lookup`, `id_consistency` |

- Runner hooks (`codes/agent/runner.py`): `observe` next to `guard.observe`, lookup and consistency checks right after the guard check,
  the hint appended to the tool message. Benchmark manifest records the file hashes and flag values.
- Tests: `tests/test_id_selection.py` (26 tests, ranker cues, row store, policy files, selector, runner behaviour, pool sanity check).
  Full suite: only the 14 known `test_process_rpc` (`pass_fds`, Windows) failures remain.

### Pool evidence (training pool only, no GPU)

- Ranker cues: spoken amount, relative-day date, superlatives (đắt hơn / rẻ nhất / gần nhất ...), distinctive name tokens, and a category
  lexicon learned from the pool (e.g. "tiền điện" -> bill type electricity). Tokens shared by every row carry no weight.
- Per-tool gate learned with 5-fold cross-fitting (the lexicon of a fold is built without it): a tool is enabled for hints when held-out
  hint precision is at least 0.9 (at least 5 hinted cases), for the check also when the check objects to at most 5% of gold IDs.
  Enabled (`configs/id_selection_v1.json`): `bill_payment.pay`, `calendar.cancel_event`, `calendar.update_event`, `chat_ott.send_message`,
  `door_lock.set_lock`, `subscriptions.cancel`, `appliances.start_cycle`. Held-out on those tools: coverage 0.57, precision 0.95, 4 false alarms
  in 217 cases. Excluded (precision below 0.9): `smart_home.*`, `household_chores.assign`, `home_automation.delete_rule`, `learning.log_progress`, `tasks.complete`, `bike_rental.reserve`.
- Lookup policy (`configs/id_lookup_policy_v1.json`, at least 85% of at least 10 gold calls had every ID value in an earlier same-app read):
  `banking.transfer`, `bill_payment.pay`, `calendar.update_event`, `food_delivery.place_order`, `learning.log_progress`, `smart_home.climate_set`, `smart_home.light_set`.
  `subscriptions.cancel` (11 of 20) and `flights.*` fail the rate gate, so group-B history-ID cases of those tools are not covered.

### Offline probe of the 17 baseline ID failures (ASR text and baseline traces, no GPU)

The controls would have changed only **one** of the 17: `train_1181` (`chat_ott.read_chat`, hint names `chat_133`, the model chose `chat_238`).
The others stay unfixed for reasons the cues cannot reach: ASR damage in the phrase that carried the cue (`train_1187` "năm chục nghìn" instead of
"năm trăm nghìn"; `train_1079` "cường nhất" instead of "gần nhất"; `train_0046` "tiền cần" instead of "truyền hình"), conditions on state
("cửa nào đang báo mở", `train_1618`) or amounts ("hơn 500 nghìn", `train_0183`), tools below the pool gate (flights, chores, music, loyalty,
maps, sms) and no-lookup history IDs (`train_1159`, `train_1583`). Expect a small gain on validation; the value is mainly on
cleaner test requests.

### A/B result (Nov 15, 2026, RTX 3060, same kernel profile as the baseline)

Run `wsl3060-id-q4` = hints + lookup policy + consistency `feedback`, all three together, against `wsl3060-release-baseline`.

| | Baseline | Q4 |
|---|---|---|
| Local score | 38.79 | **38.85** |
| State matches / fully correct | | 99 / 59 |
| Stops | | finish 141, deadline 42, clarification 17 |

- The controls fired on 28 of 200 samples: 26 hints, 3 lookup messages, 2 consistency messages. No sample changed score without one firing.
- Net change on the fired samples is about +0.13. Three samples moved: `train_0211` 0 -> 1.0 (hint), `train_1181` 0.67 -> 0 (hint),
  `train_0831` 1.0 -> 0.8 (lookup feedback, then a deadline stop). Consistency fired on `train_1159` and `train_0398` and fixed neither.
- Most hinted samples were already deadline stops in the baseline (43 of 200) and stayed at 0.

**Verdict: not adopted.** The gain is within noise, one regression traces to a hint, and feedback turns cost latency. The wrong-ID failures
are mostly out of reach for rules over the request text (ASR damage, state conditions, history IDs). The next lever is speed:
[`S1_PREFIX_CACHE.md`](S1_PREFIX_CACHE.md).
