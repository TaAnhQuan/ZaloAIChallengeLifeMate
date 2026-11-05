# Agent experiments and milestone commits

User instruction, November 5, 2026: commit each implemented design milestone
when measured accuracy or related results improve. Continue implementation
autonomously; a commit does not imply permission to push or upload submissions.

1. Establish and record the baseline before changing the design. Preserve the
   frozen validation split and the development/example exclusions. Existing raw
   recognition is fixed for paired experiments.
2. Make one reviewable design change. Diagnose and tune on reserved development
   cases; never put validation labels, answers or state snapshots into inference.
3. Compare baseline/candidate on the same IDs, text mode, model revision, decoding,
   guards, examples, limits and hardware. If one of these is the intended change,
   name it explicitly. Keep latency and failure accounting alongside task score.
4. Record before/after local approximate score, strict success, state matches,
   termination/failure counts, timing, sample count and artifact/source hashes in
   a committed report. Distinguish an observed gain from proof of generalization;
   this scorer is not proven equivalent to the organizer executable.
5. After relevant tests and verification pass, commit a measured improvement with
   a concise description of the design and measured result. Do not label a
   regression or a tooling-only milestone as an accuracy improvement. Preserve
   unsuccessful experiments as evidence, without promoting them to the default.

Keep generated reports/transcripts/weights ignored. Commit the concise result
report and reproducible commands, not organizer data or prediction transcripts.
Foundational tooling and a measured baseline can be committed as their own
milestones, clearly without an improvement claim. Release gates remain complete
sample timing, trusted runtime snapshots, offline execution and target hardware.
