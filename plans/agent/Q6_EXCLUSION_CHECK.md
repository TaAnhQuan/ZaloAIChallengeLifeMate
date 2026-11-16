# Q6: Exclusion check for conditional / exception requests (plan; supersedes Q5 as the next experiment)

## Context

I looked at the next two loss categories on the best run (`reports/policy-ab-v1/wsl3060-prefix-cache`, 40.55): 15 `extra_write` samples (5.8 points)
and 18 `missing_call` samples (7.6 points). The finding changes the plan (Q5 is shelved, see below):

- **They are mostly the same problem: requests with a condition or an exception.** 83 of the 200 validation requests contain "nếu / trừ / thì / đừng / khỏi /
  không thì"; they score **31.7 vs 46.9** for plain requests. **14 of the 15 extra writes and 24 of the 33 extra-write + missing-call samples are conditional.**
- **The agent writes one item too many because it ignores the exception, although the answer is visible in the tool result it just read.**
  - `train_0091` / `0126` / `0318`: "trả các hoá đơn ... trừ hoá đơn trên 500 nghìn" - `list_bills` shows `bill_01` at 850,000; the agent pays it anyway.
  - `train_0159` / `0307` / `0319` / `0356`: "tắt hết đèn tầng 2, phòng nào đang bật điều hoà thì để nguyên" - `get_status` shows `ac_bedroom` on; the agent switches that room's light off.
  - `train_0252` / `0277`: "quạt thì đừng bật" - the agent calls `smart_home.fan_set` anyway.
  - Also: `0313` pays the same bill twice, `1105` reschedules twice, `1618` locks a third door; `0006` / `0739` / `0213` act although the stated condition (price below X, usage above Y) is false.
- **Demonstrations do not fix it.** The retrieved examples for `0319` (`train_0202`, `0129`) and `0091` (`train_0242`, `0184`) are the *same sentence template with the right answer*, but
  with different IDs, so the 4B model cannot copy them and does not evaluate the exception. `prompts.POLICY` has no rule about conditions or exceptions at all.
- **The templates are deterministic in the training pool** (`splits/train_ids.json`, gold text and gold results, checked read-only):

| Family | Pool records | Check on gold |
|---|---|---|
| bills, "trừ/riêng ... trên N nghìn" | 8 | gold never pays a row above N: 8 of 8 |
| lights off, "phòng nào đang bật điều hoà thì để nguyên" | 22 | gold never switches a light in a room whose climate is on: 22 of 22 |
| "quạt đừng/khỏi bật" | 16 | gold never turns the fan on (to be re-verified in step 1) |
| other if/then/except wording | 174 | varied; not part of this plan |

  The validation set has about 9-10 failing samples in these three families (each about 0 -> 1.0 if fixed): **a realistic gain of +3 to +4 points, the largest identifiable block left.**

**Why Q5 (ask when unresolved) is shelved:** the offline check found no usable signal (26% precision; 9 of the 16 misses have no lookup at all). That conclusion stays in
`plans/agent/Q5_ASK_WHEN_UNRESOLVED.md`; after approval I add one line there pointing to this plan.

## Design (opt-in `--exclusion-check off|audit|block`, default off)

A new module `codes/agent/exclusion_check.py` with one `ExclusionChecker` per sample, built like `IdSelector` (`codes/agent/id_selection.py`: `observe(name, args, result)`
records rows; request text arrives with the `AgentRequest`). Three deterministic rules, each = a trigger on the request text plus an evaluator on observed rows:

1. **Bills over a threshold.** Trigger: exception word (trừ / riêng / chừa ra / giữ lại / để đó) followed within a few words by "trên|hơn N nghìn|triệu" (spoken numbers via `codes/vi_text`).
   Excluded = listed bills whose `amount` exceeds N. A `bill_payment.pay` for an excluded `bill_id` is blocked.
2. **Lights vs climate.** Trigger: "tắt ... đèn" + a clause "phòng nào đang bật điều hoà (thì) để nguyên / trừ". Excluded = lights whose `room` has a climate device with `state.mode != "off"`
   (from `smart_home.get_status`). A `smart_home.light_set` power off for such a light is blocked.
3. **Negated device.** Trigger: "quạt ... đừng|khỏi|không ... bật" (also "đèn/điều hoà" variants learned from the pool). Blocks `smart_home.fan_set` with `power: on`.
4. **Repeated write (generic, optional).** The same write tool on the same ID twice in one sample (`0313`, `1105`, `1618`): enabled only if the pool shows gold never repeats it (checked in step 1).

Behaviour in `block` mode: the proposed call is **not executed** (same as `ActionGuard` rejecting a call, so nothing extra is submitted) and a `CONTROLLER_FEEDBACK
{"error":"excluded_by_request","chosen":ID,"reason":"..."}` goes back to the model; at most two blocks per sample, then the call is allowed (never loops). `audit` only logs the trace event
`exclusion_check`. Q4 showed that hints are ignored; blocking is justified only because the rules have 100% precision on the pool. The controller never writes `tool_calls`.

Wiring (same pattern as Q4): hook in `codes/agent/runner.py` next to the guard check (CRLF - byte-exact edit scripts) and `selector.observe` after `guard.observe`; `codes/agent/benchmark.py`
flag + manifest key (`exclusion_check`, source-hash list). `configs/release_agent_v1.json` stays untouched (only minhnk7).

## Steps

1. **Offline go/no-go, no GPU** (`codes/evaluation/exclusion_check_eval.py`, replays gold sequences from `label.tool_results`, like `ask_policy_eval.py`):
   - Pool: for every gold write call, would a rule block it? **Required: 0 false blocks.** Report triggers per family and per rule.
   - Validation with the ASR transcripts and the baseline traces: how many of the failing extra-write samples would be blocked (ASR damage can hide the trigger, e.g. "tắt cả" for "tắt hết"),
     and **no currently-correct sample may be blocked.** Go only if at least 6 of the ~10 are caught.
2. Implement `exclusion_check.py`, runner/benchmark wiring, `tests/test_exclusion_check.py` (each rule with triggering and non-triggering text, rows from real result shapes, two-block limit,
   off = unchanged behaviour, pool gold never blocked - skipped when data is absent).
3. A/B on the RTX 3060 (WSL, `vrun.sh`, same kernel profile) **on top of `--prefix-cache`**, baseline = `wsl3060-prefix-cache` 40.55: run 1 `audit` (expect no change, log what would fire),
   run 2 `block`. Per-sample attribution (event fired vs score change); deadline noise about +-1 point per run, so only attributed samples count.
4. Write results and verdict into `plans/agent/Q6_EXCLUSION_CHECK.md` (new; saved from this plan, linked from `plans/README.md`); hand minhnk7 the flag only if the gain is attributable and no correct sample was blocked.

## Follow-ups only if step 1 passes (not in this plan)

- The 174 pool records with other if/then wording (`0006`, `0213`, `0739`: act although the condition is false): a generic numeric condition evaluator over read results.
- Cheaper: a prompt rule for conditions (`ask_when_ambiguous` gave nothing, so low expectation) as a separate optional arm.
- `missing_call` is largely ASR damage (`1151`, `1171`, `1148`, `0959`: wrong tool family heard) plus skipped condition reads (`1078`, `1122`, `1184`, `1372`, about 0.2-0.5 each); not addressable by this check.

## Critical files and reuse

- New: `codes/agent/exclusion_check.py`, `codes/evaluation/exclusion_check_eval.py`, `tests/test_exclusion_check.py`, `plans/agent/Q6_EXCLUSION_CHECK.md`.
- Edit: `codes/agent/runner.py`, `codes/agent/benchmark.py` (both CRLF), `plans/README.md`, `plans/agent/Q5_ASK_WHEN_UNRESOLVED.md` (cross-reference line).
- Reuse: `id_selection._lists` / `IdSelector.observe` (row store), `id_selection.fold` (accent folding), `codes/vi_text` (spoken amounts), `ask_policy_eval.py` structure (gold replay),
  `prompts.feedback_message`, runner guard-feedback path, `.runtime/wsl-setup/vrun.sh`.

## Verification

- `python -B -m unittest tests.test_exclusion_check tests.test_agent_runner tests.test_id_selection` pass; full suite only the 14 known Windows `pass_fds` failures.
- Step 1 numbers recorded (0 false blocks on the pool; >= 6 of ~10 validation samples caught; 0 correct samples blocked).
- A/B vs `wsl3060-prefix-cache`: `audit` identical scores; `block` improves the targeted samples and no regression traced to a rule; deadline stops not increased.

## Risks

- Narrow coverage: three families = about 3.5% of the pool; the gain is bounded (+3 to +4) and tied to templates that may be rarer in the hidden test set (the test set draws from the same generator, so the same templates should recur, but this is not guaranteed).
- ASR damage in the trigger words; mitigated by accent-folded matching and a measured catch rate on ASR text (step 1).
- A wrong block turns a correct sample into a miss: guarded by 0 false blocks on 1,310 pool records, audit first, two-block cap.

## Implemented and measured (Nov 16, 2026)

- Code: `codes/agent/exclusion_check.py` (`ExclusionChecker`: bills over/under a spoken limit, rooms whose AC is on, negated devices), runner hook
  (`run_sample(..., exclusion_check="off|audit|block")`), `benchmark --exclusion-check`, manifest key; `codes/evaluation/exclusion_check_eval.py`;
  `tests/test_exclusion_check.py` (14 tests). Full suite: only the 14 known Windows `pass_fds` failures.
- Step 1 (offline): **0 false blocks on all 1,310 pool records**; on the prefix-cache run's traces with ASR text, 9 samples would be blocked, none of them fully correct today.
  The optional "repeated write" rule was dropped: it falsely blocked 2 gold `loyalty.redeem` calls.
- Deviation from the plan: the `audit` run was skipped; the offline replay of the previous run's traces gives the same information, so the single GPU run was `block`.

| 200-case A/B, RTX 3060, same kernel profile | `--prefix-cache` | + `--exclusion-check block` |
|---|---|---|
| Local score | 40.55 | **42.10** |
| State matches / fully correct | 102 / 59 | 104 / 66 |
| Stops | deadline 13 | deadline 19, clarification 20, finish 161 |
| Median latency | 10.8 s | 12.1 s |

- The check fired on exactly the 9 predicted samples: 7 improved (`0091`, `0126`, `0159`, `0307`, `0356` 0 -> 1.0; `0252`, `0277` 0.86 -> 1.0), 2 unchanged (`0183`, `0319`, still wrong for another reason). Net on the fired samples **+2.64 points**; no fired sample got worse.
- Three samples changed without a block (`0016`, `0410`, `1600`), all finish -> deadline: timing noise in a run that was about 1.3 s per sample slower (the same two samples moved the same way in the Q2 v3 run). They account for the gap between +2.64 and the reported +1.55.

**Verdict: adopt as opt-in (`--exclusion-check block`).** Attributable +2.6 on validation, zero regressions traced to a rule, 0 false blocks on the pool.
Not covered (see follow-ups above): `0318` (ASR dropped the number), other if/then wording (`0006`, `0213`, `0739`), the door family (`1618`).

## Release check and hand-off (Nov 16, 2026)

### Gates on the exact release settings (`wsl3060-release-exclusion`)

`vrun.sh wsl3060-release-exclusion --exclusion-check block`: the release flags of `configs/release_agent_v1.json` plus the check, **no prefix cache**, RTX 3060, same kernel profile and 28 s budget as the baseline `wsl3060-release-baseline` (38.79).

| | Baseline | + `exclusion_check` block |
|---|---|---|
| Local score | 38.79 | **39.93** |
| State matches / fully correct | | 100 / 63 |
| Stops | deadline 43 | finish 138, deadline 45, clarification 17 |

1. **Equivalence: pass.** 148 samples with no check event and no deadline stop in either run: **148 identical `tool_calls`, 0 different** (44 skipped for deadline stops). So the opt-in Q2/Q3/Q4/prefix-cache code in this tree does not change release behaviour.
2. **Attribution: pass.** The check fired on 8 samples, all from the predicted list (`0126` was not reached before its deadline). Net **+1.14** on them: `0091` 0 -> 1.0, `0159` 0 -> 1.0, `0277` 0.86 -> 1.0, `0356` 0 -> 1.0 (three of these still ended in a deadline stop but with the right state), `0252` 0.86 -> 0 (finish -> deadline stop: a timing swing, not a rule decision), `0183`, `0307`, `0319` unchanged. Two samples changed without any event (`0113` 1.0 -> 0, `0389` 0 -> 1.0), both deadline stops in both runs: noise, net 0.
3. **Score: pass.** 39.93 >= 38.79. The gain is smaller than the prefix-cache run (+1.55) because the release path has 45 deadline stops on this slower laptop GPU, which cut off several fixes; the grader's faster GPU should be closer to the +2.6 attributable.

### Public-test trigger check (no GPU, no labels)

Rule triggers on request text: round-2 ASR transcripts (`reports/round2-runs/A4a-public-ollama-dev`) **10 of 634 (1.6%)**, of which 8 are the real templates (lights vs AC/fan, negated fan, bills over a limit) and 2 harmless (the amount rule
only acts on `bill_payment.pay`); base-model transcripts 4 of 634. On the pool the rate is 4.4% (gold text) and 4.5% on validation, so the public test has fewer of these templates: expect about **+1 point** there,
not +2.6, with a very small risk (a blocked call is at most two per sample).

### Hand-off to minhnk7

1. Build from the commit on branch `Docker-WSL-setup` that contains `codes/agent/exclusion_check.py` (see the commit list in the message).
2. In `configs/release_agent_v1.json` add one key: `"exclusion_check": "block"` (your commit; the file stays yours).
3. Rebuild: `docker build -f docker/Dockerfile.DRAFT -t zac2026-lifemate:v2 .`
4. Canary: `scripts/docker_release_check.sh zac2026-lifemate:v2 <data-folder> <ids-file-of-the-first-10-validation-cases>`. `train_0091` is the 9th of these 10 cases and the check turns it from 0 to 1.0, so expect
   **27.5 instead of 17.5** for both `predict.sh` and the notebook (deadline samples can differ by timing). In the 200-case run it was a deadline stop in both runs and still moved to 1.0.
5. Export (`docker save | gzip`), record the new MD5 in `OPEN_WORK_DIVISION.md`, hand the tarball to TaAnhQuan. If any step fails, v1 (`72439f05...`) stays the entry.
