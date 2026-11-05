# Plans and findings

Plans are grouped by area. Save new plans as `plans/<area>/<TOPIC>.md` and link them here.

- `PROJECT_LAYOUT.md`: the repository layout, who owns what, and what is still missing.
- `TEAMMATE_MVP.md`: agent teammate's phased plan for a first public submission
  and reproducible offline Docker draft; start here for MVP implementation.

ASR workstream (`asr/`):

- `asr/HISTORY_ASR.md`: ASR workstream, ownership, output contract, and checks.
- `asr/ASR_TASK1_PUBLIC_HISTORY.md`, `asr/ASR_TASK2_PROVENANCE.md`: task checklists
  (public-test history transcripts; fingerprinted final-request transcripts).
- `asr/ASR_LIBRARY_PLAN.md`: turning `codes/zaic_asr` into a thread-safe library for the agent.
- `asr/ASR_HANDOFF_AGENT.md`: how the agent teammate uses the ASR library and the exported transcripts.

Historical (`archive/`):

- `archive/EXPLORATION_PLAN.md`: exploration checklist dated October 29.
- `archive/FINDINGS_DRAFT.md`: early findings; newer results are in notebook section 20.

The historical documents mention notebook names and paths used before the
reorganization. The current notebook is
`notebooks/data_explore_with_asr_result.ipynb`; code is under `codes/`.
Use the root README for current commands. Historical scoring assumptions should
be checked against the official competition page rather than treated as rules.
