# LifeMate: a Vietnamese voice agent that operates apps through tools

A speech-to-action system built for the **Zalo AI Challenge 2026 (LifeMate track)**. A user speaks a request in Vietnamese
("Nhắc tôi họp lúc ba giờ chiều mai", "Tắt hết đèn tầng một, phòng nào đang bật điều hòa thì để nguyên đèn"); the system
transcribes it, decides which app tools to call, runs them against a simulated phone, and leaves the environment in the right state.

It runs fully **offline** on one GPU, within **30 seconds per request**, with a **fine-tuned ASR model under 0.25B parameters and a 4B LLM**.

## How it works

```mermaid
flowchart LR
  A[Audio request + history] --> B[ASR<br/>PhoWhisper-small + LoRA, beam 5]
  B --> C[Agent loop<br/>Qwen3.5-4B, NF4, JSON-constrained]
  C -->|proposed call| D[Controller<br/>guards, policies, exclusion check]
  D -->|validate, then call| E[Organizer ToolEnv<br/>one per sample]
  E -->|tool result| C
  E --> F[tool_calls + state_hash]
```

- **ASR** ([`codes/zaic_asr`](codes/zaic_asr)): PhoWhisper-small fine-tuned with LoRA on the organizer's training split and merged
  (241.7M parameters). A thread-safe library with a content-keyed cache, pinned model revision and a verified file manifest.
- **Agent** ([`codes/agent`](codes/agent)): Qwen3.5-4B (4.66B parameters, 4-bit NF4 weights) proposes one tool call per turn as
  grammar-constrained JSON. Demonstrations are retrieved per request (TF-IDF over the training pool). At most 8 calls per request.
- **Controller**: the model never writes the output. Calls are validated with `env.validate`, executed with `env.call`, and the
  submission is read back from `env.get_tool_calls()` and `env.get_state_hash()`. Rule layers handle argument conventions, contact
  lookups, relative dates and spoken numbers, clarification questions, and requests with exceptions ("except bills over 500 thousand").
- **Per-sample deadline runtime** ([`codes/agent/sample_runtime.py`](codes/agent/sample_runtime.py)): one clock covers ASR and agent;
  when time runs out, the calls already executed are kept. A fixed Triton kernel profile removes run-to-run variation on the same GPU.
- **Release image**: a CUDA 13 Docker image with both pinned environments, weights inside, no network at run time
  ([`docker/`](docker), [`scripts/docker_release_check.sh`](scripts/docker_release_check.sh)).

## Results

All scores are **local**: a frozen 200-case validation split with an approximate re-implementation of the metric
(state-hash gate × per-sample call F1, see [`codes/evaluation`](codes/evaluation)). They are **not organizer scores**.

| Stage | Measure | Result |
|---|---|---|
| ASR fine-tuning (LoRA on PhoWhisper-small) | word error rate, 200 held-out samples | **34.9% → 13.2%** (95% CI 12.0–14.6) |
| Agent with the tuned ASR, policies and number/date hints | local score | 33.8 |
| + contact recovery, date hints | local score | 35.2 |
| + per-request demonstration retrieval | local score | **40.5** |
| + exclusion check (blocks calls the request excluded) | A/B on one RTX 3060, same settings | 40.6 → **42.1** |

Other measurements: the exclusion check fired on 9 validation samples, improved 7 and made none worse, and raised no false block on
1,310 training-pool records. A prefix KV cache for the hybrid Qwen3.5 model gave +1.8 points by finishing more samples before the
deadline. A full run of the release entry point over the 634-row public test set finished with no errors (median 20 s per sample on an
RTX 3060 inside WSL2; one third of the samples hit the 28 s agent deadline there, which a faster GPU avoids).

## What did not work (and was not shipped)

Each idea was an opt-in flag, scored on all 200 validation cases before adoption. The ones that failed are documented in
[`plans/agent`](plans/agent): argument-convention policy v3 (+0.06), ID selection (+0.06), asking when unresolved (offline check: no-go),
a prompt rule for ambiguous requests (no effect), LLM fine-tuning (no-go), and an ASR retrained on more data that lowered the end-to-end score
(27.65 vs 28.51) despite a lower WER. Per-sample attribution showed that run-to-run noise from deadline stops is about ±1 point,
so smaller gains are not claimed.

## Status

This project was built during the competition. The final Docker image was completed and verified locally, but the submission window
closed before it was uploaded, so **it has no official leaderboard score** and was not evaluated on the private test set.
Everything above can be reproduced with the organizers' data.

## Repository layout

```text
codes/zaic_asr/       ASR library (model, audio, fingerprints, runtime)
codes/agent/          agent loop, controller, policies, backends, Docker predict entry
codes/evaluation/     frozen splits, local scorer, error analysis, A/B tools
codes/asr_tools/      transcript export, WER and review reports
codes/vi_text/        Vietnamese number and date parsing
training_code/        ASR fine-tuning recipe and download URLs
docker/ scripts/      release image and checks
configs/              policies, kernel profiles, synthetic example demonstrations
tests/                641 unit tests (no data or model needed)
docs/                 architecture and ASR reports, reproduction guide
plans/                engineering log: plans, A/B results and decisions
```

## Reproduce

The organizers' dataset is not included and may not be redistributed. See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for how to build the
files that depend on it, and [`training_code/README.md`](training_code/README.md) for the ASR training recipe and model URLs.

```bash
python -B -m unittest discover -s tests      # runs without data or models
```

On Windows, 14 tests that rely on `pass_fds` (a POSIX feature) fail; run the suite on Linux or WSL.

## Team and credits

- **TaAnhQuan**: ASR fine-tuning and ASR library, local scorer and frozen validation split, error analysis, exclusion check, prefix KV cache,
  and the A/B experiments.
- **minhnk7**: agent runtime and controller, sample-deadline runtime, kernel profiles, argument and clarification policies,
  demonstration retrieval, Docker release image.

Models: [PhoWhisper](https://huggingface.co/vinai/PhoWhisper-small) (VinAI) and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Alibaba),
used under their own licenses. Dataset and evaluation tools belong to the Zalo AI Challenge organizers.

## License

MIT for the code in this repository (see [`LICENSE`](LICENSE)). The model weights and the challenge data have their own terms.
