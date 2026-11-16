# S1: Prefix KV cache across agent turns (speed → fewer deadline stops)

## Context

Q4 (ID selection) gave 38.85 vs 38.79, so it is not adopted. On the 200-case validation run on the RTX 3060 (`reports/policy-ab-v1/wsl3060-release-baseline`), the largest loss is the deadline:

- **43 of 200 samples stop at the 28 s deadline, and only 5 of them match the final state.**
- **A turn takes a median 4.6 s for about 22 output tokens.** Nearly all of that is prefill of a ~6.6k-token prompt: tool schemas ~4.0k (about 43 tools), demonstrations ~1.5k, policy ~560, history ~280.
- **Samples that hit the deadline need about 5 turns; finished samples need 3.**
- [backend.py:132-209](codes/agent/backend.py#L132-L209) calls `model.generate` with a fresh cache on every turn. Yet the runner only *appends* messages ([runner.py:105-121](codes/agent/runner.py#L105-L121)), so the first ~6.5k tokens are identical on every turn of a sample.

**Goal.** Prefill the shared prefix once per sample and reuse its cache on later turns. Each later turn should then prefill only its new tokens (a few hundred), cutting it from ~4.6 s to ~1 s.

**Expected gain.** About +5 to +10 points on the 3060. The upper bound is about +15, if every deadline sample finished at the normal success rate. It also helps the grading GPU (A30 or RTX 5090).

**Rules.** The change is opt-in and off by default. Outputs stay greedy and deterministic. No task data or labels are involved: this is a pure inference optimisation.

## Feasibility (checked)

- **Continuation from a cached prefix is supported.** In Transformers 5.22.1, Qwen3.5's linear-attention layers ([modeling_qwen3_5.py:548-641](.runtime/agent-venv/Lib/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py#L548-L641)) accept a multi-token chunk on top of an existing cache. The conv state is concatenated, and the chunk delta-rule runs with `initial_state=recurrent_state`.
- **The prefix boundary must be exactly the end of the cache.** The recurrent state cannot be rolled back to an arbitrary point, so the cache has to end exactly at the stored prefix.
- **The safe prefix ends at the current request.** Use the rendered initial messages (system, history, CURRENT_REQUEST) *without* the generation prompt. This avoids any dependence on how the chat template re-renders earlier assistant turns (the `<think>` block for empty thinking).

## Design

In [codes/agent/backend.py](codes/agent/backend.py), `TransformersBackend(..., prefix_cache=False)`:

1. **Build the prefix once per conversation.** On `generate(messages)`, render the full prompt as today. Separately render `messages[:k]` with `add_generation_prompt=False`, where `k` is the count of leading non-assistant messages, i.e. the initial build from `build_messages`.
   - Tokenize both, and require the prefix ids to be an exact token prefix of the full ids. Otherwise use the uncached path.
2. **Store one prefix per backend**: `self._prefix = (prefix_ids tuple, cache)`.
   - If the new prompt's prefix ids equal the stored ones, reuse it.
   - Otherwise (new sample), drop the old one, then run one forward pass over `prefix_ids` with a fresh cache (no logits kept beyond the last). Use the same `sdpa_kernel(allowed)` and `inference_mode` as generation, then store the result.
   - Only one prefix is held at a time, so memory stays at about 0.3 GB on top of the current run.
3. **Generate from a copy of the stored cache.** Call `model.generate(input_ids=full_ids, past_key_values=copy.deepcopy(cache), ...)` with the same options as today. generate skips the cached positions and only prefills the suffix.
   - Assert after the call that the cache length equals the full length plus generated tokens.
   - The prefix prefill counts against the first turn's deadline, as now. Add the Deadline stopping criterion check before building the prefix.
4. **Fall back on any problem.** If the prefix does not match, or the cache class has no deepcopy support, use the existing path. Record `prefix_cached_tokens` and `prefix_build_seconds` in each `generations` record and count fallbacks.
5. **Isolate samples.** The key is the exact token ids, so a different sample can never reuse a cache. Expose `backend.reset_prefix()` as a defensive call at the start of each sample in [runner.py](codes/agent/runner.py) (a `hasattr` check, so other backends are unaffected).
6. **Incompatibility.** `prefix_cache` together with `audit=True` raises in v1, because the audit hook records the first forward.
7. **Kernel profiles.** The pinned FLA profile ([kernel_profile.py](codes/agent/kernel_profile.py)) pins one config per kernel *name*. `check_coverage` fails only if a new kernel name tunes.
   - If the continuation path introduces one, extend `warm_up` to run a neutral prefix followed by a cached continuation when `prefix_cache` is on.
   - Then capture `configs/kernel_profiles/qwen35-rtx3060-nf4-prefix-v1.json` (no task text, same capture flow).
   - The release `kernel_warmup` path already pins late tunes (`pin_tuned`).
8. **Wiring.**
   - [benchmark.py](codes/agent/benchmark.py): `--prefix-cache` flag, `prefix_cache` in the manifest and provenance.
   - [model_service.py](codes/agent/model_service.py): `--prefix-cache` passed to `TransformersBackend` (release RPC path).
   - [release_config.py](codes/agent/release_config.py) gets a key later; only minhnk7 edits `configs/release_agent_v1.json`.
   - CRLF files are edited with byte-exact scripts, as before.

## Steps

1. Save this plan as `plans/agent/S1_PREFIX_CACHE.md` and link it from `plans/README.md`. Add the Q4 result table and the "not adopted" verdict to `plans/agent/Q4_ID_SELECTION.md`.
2. Implement backend changes, the runner reset hook, and the benchmark and model_service flags.
3. Unit tests (`tests/test_prefix_cache.py`, no GPU), using a fake tokenizer and model:
   - prefix split and token-prefix check
   - fallback on mismatch
   - reuse within a sample, rebuild on a new sample
   - audit+prefix raises
   - flag off gives the unchanged call path
4. GPU equivalence smoke on the RTX 3060 (WSL, `vrun.sh`, baseline kernel profile), 20 samples, gold text, both modes:
   - per-turn output identical rate (expect most identical; differences come only from chunk-boundary numerics)
   - per-turn seconds for turns 2 and later
   - fallbacks = 0
   - no `check_coverage` failure (otherwise do step 7 of the design)
5. 200-case A/B: `wsl3060-prefix-cache` = the baseline flags + `--prefix-cache`, same machine and kernel profile as the 38.79 baseline. Report:
   - score, state matches, deadline stops, median latency
   - per-sample changes split into deadline→finish (speed) versus same-termination (numeric drift)
6. If the gain holds, run a second A/B with `--prefix-cache` + Q2 `configs/argument_policy_v3.json` for the hand-off.
7. Write the results and verdict into the plan file. Hand minhnk7 the flag and evidence for `release_agent_v1.json`.

## Critical files

- Edit: [codes/agent/backend.py](codes/agent/backend.py), [codes/agent/runner.py](codes/agent/runner.py) (CRLF), [codes/agent/benchmark.py](codes/agent/benchmark.py) (CRLF), [codes/agent/model_service.py](codes/agent/model_service.py), possibly [codes/agent/kernel_profile.py](codes/agent/kernel_profile.py) (warm-up continuation), [plans/README.md](plans/README.md), [plans/agent/Q4_ID_SELECTION.md](plans/agent/Q4_ID_SELECTION.md).
- New: `tests/test_prefix_cache.py`, `plans/agent/S1_PREFIX_CACHE.md`.
- Reuse: `prompts.build_messages` (the initial messages are the prefix), the existing `sdpa_kernel`/Deadline/JSON-decoder logic in `generate`, `kernel_profile.warm_up`/`pin_tuned`, `.runtime/wsl-setup/vrun.sh`.

## Verification

- `python -B -m unittest tests.test_prefix_cache tests.test_agent_runner` pass. Full suite shows no new failures (14 known Windows `pass_fds` errors).
- Smoke: fallbacks 0. Turn ≥2 latency drops by about 3×. Output identity rate is reported.
- A/B vs `wsl3060-release-baseline`: fewer deadline stops (43 → target < 20), higher score. Every changed sample is classified by termination reason.

## Risks

- **Numeric drift.** Chunked prefill with a split boundary is not bit-identical to one-shot prefill, so a few greedy answers change either way. The A/B measures it.
- **New kernel tuning.** The continuation path may trigger a new Triton kernel tune, which breaks the fixed profile. Mitigation: warm-up continuation and a new profile, captured without task text.
- **Template rendering.** If the template renders the initial messages differently once later turns follow, the prefix check falls back to the uncached path. This is safe, but there would be no gain. The fallback counter catches it in the smoke.
- **Time.** Final upload is Nov 16 23:59 and the plan needs about 0.5 day of work plus two ~65 min GPU runs. Stop after step 5 if the result is unclear.

## Implemented and measured (Nov 15, 2026)

- Code: `TransformersBackend(prefix_cache=...)` (`begin_sample`, `_prefix_cache_for`), `runner.run_sample` calls `backend.begin_sample(len(messages))`,
  `benchmark --prefix-cache` (manifest key `prefix_cache`), `backend_select` passes it through (Ollama rejects it). Tests: `tests/test_prefix_cache.py` (8, no GPU);
  full suite shows only the 14 known Windows `pass_fds` failures. `model_service.py` / `release_config.py` are not wired yet (minhnk7).
- Finding: a short query over a longer cached key needs an attention mask, so FlashAttention reports "No available kernel". The cached
  continuation therefore also allows the memory-efficient SDPA kernel (decode and the uncached path are unchanged). No new FLA kernel was tuned, so no new kernel profile was needed.
- Smoke (20 samples): turn 2+ latency 5.9 s -> 2.6 s, median time per sample 27.8 s -> 14.9 s.

| 200-case A/B, RTX 3060, same kernel profile | Baseline | `--prefix-cache` |
|---|---|---|
| Local score | 38.79 | **40.55** |
| State matches / fully correct | | 102 / 59 |
| Stops | finish 139, clarification 18, deadline 43 | finish 167, clarification 20, deadline 13 |
| Median latency | 16.2 s | 10.8 s |

- All 683 generations used the cache (0 fallbacks).
- Attribution: deadline -> finish on 28 samples = +1.58 points; deadline -> clarification 2 samples = 0; samples that kept the same stop reason
  (170) changed score on only 3 = +0.08 (numeric drift is negligible). Of the 28 newly finished samples 9 now match the state (mean score 0.26): they are hard samples, so speed alone recovers only part of the deadline loss.
- 13 samples still stop at the deadline (e.g. `train_0076`, `0105`, `0109`, `0165`, `0201`, `0283`, `0295`).

**Verdict: adopt as opt-in, +1.76 on validation (about +1.7 attributable), zero regressions traced to it.** Remaining speed ideas: install `causal_conv1d`
(Transformers warns it falls back to a slow PyTorch path), trim schemas for the unused apps, and stack with Q2 `argument_policy_v3` (+0.9).

### Combined run: prefix cache + Q2 `argument_policy_v3` (Nov 16, 2026)

`reports/policy-ab-v1/wsl3060-prefix-v3` = `--prefix-cache --argument-policy configs/argument_policy_v3.json`, same machine and kernel profile.

| | Baseline | `--prefix-cache` | + Q2 v3 |
|---|---|---|---|
| Local score | 38.79 | 40.55 | **40.61** |
| State matches / fully correct | | 102 / 59 | 100 / 60 |
| Stops | deadline 43 | deadline 13 | deadline 20, call_limit 1 |
| Median latency | 16.2 s | 10.8 s | 12.3 s |

- Versus the prefix-cache run only 6 samples changed score. Three went up where the policy fired and the stop reason is unchanged
  (`train_0574`, `0640`, `1516`). Three went down, but two of them (`0410`, `1600`) moved finish -> deadline: a timing swing (deadline noise is about +-1 point
  per run, and this run was about 1.5 s slower per sample), not a policy decision; `0165` is deadline -> call_limit.
- So Q2 v3 adds about +0.06 on top of the prefix cache in this run, below its +0.9 measured alone. Treat its gain as unproven, not harmful: no regression is attributable to it, three samples improved.

**Hand-off for minhnk7:** adopt `--prefix-cache` (+1.76, attributable). `argument_policy_v3.json` is optional (net effect within noise once the cache removes most deadline stops).
