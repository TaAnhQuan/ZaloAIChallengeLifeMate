# Phase G: final retrain and release verification

- G1: run1 recipe on 1,210 pool + 100 hold-out samples (guard clean, 4,245 clips, 798 steps, 38.7 min), merged 241,734,912 params, manifest inside the folder.
- G2 (validation look 3 of 3, none left): raw WER 12.92%, normalized 12.34%, CER 7.39%, critical-token error 6.70%, literal slots exact 77.0%, number/time spans 88.4% (small-run1: 13.20% raw).
- G3 end to end (Ollama qwen3.5:4b): 27.65 vs 28.51, diff -0.86 (95% -4.15 to +2.27), 12 better / 10 worse. Not accepted by the pre-registered rule; **small-run1 remains the release model.**
- G4 determinism: 107/107 clips identical over two runs; ASR mean 2.24 s, max 5.28 s per sample (30 samples). Training itself is not bit-reproducible (issue 15).
- Parameters: ASR 241,734,912 + Qwen3.5-4B 4,659,865,088 = 4.902B (<6B; LLM <5B).
