# ASR demo agent

A LangChain agent whose brain is a local `qwen3.5:9b` (Ollama) and whose tools call the
`codes/zaic_asr` library. It is a test bench for the ASR, **not** the competition agent: a 9B model
breaks the <5B LLM limit, and `codes/agent/` belongs to the agent teammate.

Setup (project venv): `pip install -e '.[asr,demo]'`, Ollama running with `qwen3.5:9b`, ASR weights cached
(offline by default; pass `--no-offline` to allow a download). Run from the repository root:

```powershell
# ask the agent (it finds the audio paths, then calls the transcribe tool)
python -X utf8 -m codes.demos.asr_agent "Transcribe the final request and user history of public_0006 with 2 threads"
python -X utf8 -m codes.demos.asr_agent --interactive

# no LLM: time the three ASR modes on N public-test clips
python -X utf8 -m codes.demos.asr_agent --bench 16 --workers 4
```

Tools: `find_sample_audio(split, sample_id)` returns audio paths only (never gold text);
`transcribe_audio(paths, mode, workers)` with `mode` = `single` (one thread, clip by clip), `batch`
(one thread, one batched call; default) or `threads` (N threads sharing one ASR). Paths must be `.wav`
files inside `data/`.

Measured on the RTX 3060 (16 public-test clips, same transcripts in all modes): single 0.86 s/clip,
threads(4) 0.79 s/clip, batch 0.15 s/clip. Threads do not help on one GPU, because the library lets one
batch use the model at a time; batching is the speed-up.
