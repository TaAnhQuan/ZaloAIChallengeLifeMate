#!/bin/bash
# On the laptop: pack everything a rented GPU needs for the 200-case validation runs into one tar file.
# Code comes from the working tree (git-tracked files, so source hashes match the laptop), plus the git-ignored inputs
# the run verifies: training records and tool environments, audio of the 200 validation cases, the gold replay
# report, the small-run1 ASR transcripts and the ASR model folder they were made with. The Qwen weights are NOT
# packed; setup.sh downloads them on the rental. Usage: scripts/rental/pack.sh [output.tar]
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-.runtime/rental/zaloai-rental.tar}
RUN=reports/validation-asr-small-run1-beam5
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "Commit or stash changes first, so the rental runs exactly a committed version." >&2; exit 1
fi
mkdir -p "$(dirname "$OUT")"
git ls-files -z | tar --null -T - -cf "$OUT"
python3 -c "
import json, sys
for job in json.load(open('$RUN/audio_jobs.json', encoding='utf-8')):
    for clip in job['clips']:
        print('data/train/' + clip['audio'])
" > "$OUT.audio-list"
tar -rf "$OUT" data/train/train.jsonl data/train/train_tools_catalog.json data/train/zaic_tools \
  data/train/train_environment reports/gold-replay "$RUN" .runtime/asr-finetune/small-run1/merged
tar -rf "$OUT" -T "$OUT.audio-list"
echo "Packed $(wc -l < "$OUT.audio-list") audio clips, commit $(git rev-parse --short HEAD): $OUT ($(du -h "$OUT" | cut -f1))"
rm "$OUT.audio-list"
